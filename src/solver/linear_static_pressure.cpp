#include "solver/linear_static.hpp"

#include "core/coord_sys.hpp"
#include "elements/element_factory.hpp"
#include "elements/line_elements.hpp"
#include "elements/midside_nodes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <numeric>
#include <numbers>
#include <optional>
#include <unordered_map>

namespace vibestran {

namespace {

constexpr double GP2 = 1.0 / std::numbers::sqrt3_v<double>;
constexpr std::array<double, 2> QUAD_GAUSS{-GP2, GP2};
constexpr std::array<double, 2> QUAD_WEIGHTS{1.0, 1.0};

/// Corners of a face listed as its corners followed by its midside nodes
/// (3-node and 4-node faces have no midside nodes).
size_t face_corner_count(const std::vector<int> &face) noexcept {
  return face.size() == 6 ? 3 : face.size() == 8 ? 4 : face.size();
}

Vec3 face_node_position(const ElementData &elem, const Model &model,
                        const std::vector<int> &face, size_t i);

struct DirectionSpec {
  CoordId cid{0};
  Vec3 direction{0.0, 0.0, 0.0};
};

struct QuadShapeData {
  std::array<double, 4> N{};
  std::array<double, 4> dN_dxi{};
  std::array<double, 4> dN_deta{};
};

struct Tri6ShapeData {
  std::array<double, 6> N{};
  std::array<double, 6> dN_dxi{};
  std::array<double, 6> dN_deta{};
};

bool is_shell_element(ElementType type) noexcept {
  return type == ElementType::CQUAD4 || type == ElementType::CTRIA3;
}

bool is_supported_solid_pressure_element(ElementType type) noexcept {
  return type == ElementType::CHEXA8 || type == ElementType::CHEXA20 ||
         type == ElementType::CPENTA6 || type == ElementType::CPENTA15 ||
         type == ElementType::CTETRA4 || type == ElementType::CTETRA10;
}

int dofs_per_node(const ElementType type) {
  return is_shell_element(type) ? 6 : 3;
}

int num_dofs_for_element(const ElementData &elem) {
  return dofs_per_node(elem.type) * static_cast<int>(elem.nodes.size());
}

Vec3 scaled(const Vec3 &v, const double s) noexcept { return v * s; }

Vec3 normalize_or_throw(const Vec3 &v, const std::string &context) {
  const double norm = v.norm();
  if (norm < 1e-14) {
    throw SolverError(std::format("{}: direction vector has near-zero norm",
                                  context));
  }
  return v * (1.0 / norm);
}

Vec3 direction_in_basic(const Model &model, const DirectionSpec &spec,
                        const Vec3 &position, const std::string &context) {
  Vec3 direction = spec.direction;
  if (spec.cid.value != 0) {
    auto cs_it = model.coord_systems.find(spec.cid);
    if (cs_it == model.coord_systems.end()) {
      throw SolverError(std::format(
          "{}: coordinate system {} not found for pressure direction", context,
          spec.cid.value));
    }
    const Mat3 T3 = rotation_matrix(cs_it->second, position);
    direction = apply_rotation(T3, direction);
  }
  return normalize_or_throw(direction, context);
}

QuadShapeData quad_shape_functions(const double xi, const double eta) noexcept {
  QuadShapeData s;
  s.N[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
  s.N[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
  s.N[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
  s.N[3] = 0.25 * (1.0 - xi) * (1.0 + eta);

  s.dN_dxi[0] = -0.25 * (1.0 - eta);
  s.dN_dxi[1] = 0.25 * (1.0 - eta);
  s.dN_dxi[2] = 0.25 * (1.0 + eta);
  s.dN_dxi[3] = -0.25 * (1.0 + eta);

  s.dN_deta[0] = -0.25 * (1.0 - xi);
  s.dN_deta[1] = -0.25 * (1.0 + xi);
  s.dN_deta[2] = 0.25 * (1.0 + xi);
  s.dN_deta[3] = 0.25 * (1.0 - xi);
  return s;
}

Tri6ShapeData tri6_shape_functions(const double xi, const double eta) noexcept {
  const double a = 1.0 - xi - eta;
  const double b = xi;
  const double c = eta;

  Tri6ShapeData s;
  s.N[0] = a * (2.0 * a - 1.0);
  s.N[1] = b * (2.0 * b - 1.0);
  s.N[2] = c * (2.0 * c - 1.0);
  s.N[3] = 4.0 * a * b;
  s.N[4] = 4.0 * b * c;
  s.N[5] = 4.0 * c * a;

  s.dN_dxi[0] = 1.0 - 4.0 * a;
  s.dN_dxi[1] = 4.0 * b - 1.0;
  s.dN_dxi[2] = 0.0;
  s.dN_dxi[3] = 4.0 * (a - b);
  s.dN_dxi[4] = 4.0 * c;
  s.dN_dxi[5] = -4.0 * c;

  s.dN_deta[0] = 1.0 - 4.0 * a;
  s.dN_deta[1] = 0.0;
  s.dN_deta[2] = 4.0 * c - 1.0;
  s.dN_deta[3] = -4.0 * b;
  s.dN_deta[4] = 4.0 * b;
  s.dN_deta[5] = 4.0 * (a - c);
  return s;
}

Vec3 quad_position(const std::array<Vec3, 4> &coords,
                   const std::array<double, 4> &shape) noexcept {
  Vec3 x;
  for (int i = 0; i < 4; ++i)
    x = x + coords[i] * shape[i];
  return x;
}

Vec3 tri_position(const std::array<Vec3, 3> &coords, const double n1,
                  const double n2, const double n3) noexcept {
  return coords[0] * n1 + coords[1] * n2 + coords[2] * n3;
}

Vec3 tri6_position(const std::array<Vec3, 6> &coords,
                   const std::array<double, 6> &shape) noexcept {
  Vec3 x;
  for (int i = 0; i < 6; ++i)
    x = x + coords[i] * shape[i];
  return x;
}

std::array<Vec3, 4> integrate_quad_surface_load(
    const std::array<Vec3, 4> &coords, const std::array<double, 4> &pressures,
    const Model &model, const std::optional<DirectionSpec> &direction,
    const double normal_sign, const std::string &context) {
  std::array<Vec3, 4> nodal_forces{};

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      const double xi = QUAD_GAUSS[i];
      const double eta = QUAD_GAUSS[j];
      const QuadShapeData shape = quad_shape_functions(xi, eta);

      Vec3 dx_dxi;
      Vec3 dx_deta;
      double pressure = 0.0;
      for (int a = 0; a < 4; ++a) {
        dx_dxi = dx_dxi + coords[a] * shape.dN_dxi[a];
        dx_deta = dx_deta + coords[a] * shape.dN_deta[a];
        pressure += shape.N[a] * pressures[a];
      }

      const Vec3 area_vector = dx_dxi.cross(dx_deta);
      const Vec3 position = quad_position(coords, shape.N);

      Vec3 traction_measure;
      if (direction) {
        const Vec3 dir_basic =
            direction_in_basic(model, *direction, position, context);
        traction_measure = scaled(dir_basic, pressure * area_vector.norm());
      } else {
        traction_measure = scaled(area_vector, normal_sign * pressure);
      }

      const double weight = QUAD_WEIGHTS[i] * QUAD_WEIGHTS[j];
      for (int a = 0; a < 4; ++a) {
        nodal_forces[a] =
            nodal_forces[a] + traction_measure * (shape.N[a] * weight);
      }
    }
  }

  return nodal_forces;
}

std::array<Vec3, 3> integrate_tri3_surface_load(
    const std::array<Vec3, 3> &coords, const std::array<double, 3> &pressures,
    const Model &model, const std::optional<DirectionSpec> &direction,
    const double normal_sign, const std::string &context) {
  static constexpr std::array<std::array<double, 2>, 3> tri_gauss{{
      {1.0 / 6.0, 1.0 / 6.0},
      {2.0 / 3.0, 1.0 / 6.0},
      {1.0 / 6.0, 2.0 / 3.0},
  }};
  static constexpr double tri_weight = 1.0 / 6.0;

  std::array<Vec3, 3> nodal_forces{};
  const Vec3 dx_dxi = coords[1] - coords[0];
  const Vec3 dx_deta = coords[2] - coords[0];
  const Vec3 area_vector = dx_dxi.cross(dx_deta);
  const double area_scale = area_vector.norm();

  for (const auto &gp : tri_gauss) {
    const double xi = gp[0];
    const double eta = gp[1];
    const double n1 = 1.0 - xi - eta;
    const double n2 = xi;
    const double n3 = eta;
    const std::array<double, 3> shape{n1, n2, n3};
    const double pressure =
        n1 * pressures[0] + n2 * pressures[1] + n3 * pressures[2];

    Vec3 traction_measure;
    if (direction) {
      const Vec3 position = tri_position(coords, n1, n2, n3);
      const Vec3 dir_basic =
          direction_in_basic(model, *direction, position, context);
      traction_measure = scaled(dir_basic, pressure * area_scale);
    } else {
      traction_measure = scaled(area_vector, normal_sign * pressure);
    }

    for (int a = 0; a < 3; ++a) {
      nodal_forces[a] =
          nodal_forces[a] + traction_measure * (shape[a] * tri_weight);
    }
  }

  return nodal_forces;
}

std::array<Vec3, 6> integrate_tri6_surface_load(
    const std::array<Vec3, 6> &coords, const std::array<double, 3> &pressures,
    const Model &model, const std::optional<DirectionSpec> &direction,
    const double normal_sign, const std::string &context) {
  // The 7-point degree-5 rule (weights for the area-1/2 simplex).  On a
  // curved face the integrand N_a |dx/dxi x dx/deta| p has degree 2 + 2 + 1,
  // so the consistent load is exact for a linearly varying pressure.
  const double r15 = std::sqrt(15.0);
  const double a1 = (6.0 - r15) / 21.0, a2 = (6.0 + r15) / 21.0;
  const double w1 = (155.0 - r15) / 2400.0, w2 = (155.0 + r15) / 2400.0;
  const std::array<std::array<double, 3>, 7> tri_gauss{{
      {1.0 / 3.0, 1.0 / 3.0, 9.0 / 80.0},
      {a1, a1, w1},
      {1.0 - 2.0 * a1, a1, w1},
      {a1, 1.0 - 2.0 * a1, w1},
      {a2, a2, w2},
      {1.0 - 2.0 * a2, a2, w2},
      {a2, 1.0 - 2.0 * a2, w2},
  }};

  std::array<Vec3, 6> nodal_forces{};

  for (const auto &gp : tri_gauss) {
    const double xi = gp[0];
    const double eta = gp[1];
    const double weight = gp[2];
    const double n1 = 1.0 - xi - eta;
    const double n2 = xi;
    const double n3 = eta;

    const Tri6ShapeData shape = tri6_shape_functions(xi, eta);
    Vec3 dx_dxi;
    Vec3 dx_deta;
    for (int a = 0; a < 6; ++a) {
      dx_dxi = dx_dxi + coords[a] * shape.dN_dxi[a];
      dx_deta = dx_deta + coords[a] * shape.dN_deta[a];
    }

    const Vec3 area_vector = dx_dxi.cross(dx_deta);
    const double pressure =
        n1 * pressures[0] + n2 * pressures[1] + n3 * pressures[2];

    Vec3 traction_measure;
    if (direction) {
      const Vec3 position = tri6_position(coords, shape.N);
      const Vec3 dir_basic =
          direction_in_basic(model, *direction, position, context);
      traction_measure =
          scaled(dir_basic, pressure * area_vector.norm());
    } else {
      traction_measure = scaled(area_vector, normal_sign * pressure);
    }

    for (int a = 0; a < 6; ++a) {
      nodal_forces[a] =
          nodal_forces[a] + traction_measure * (shape.N[a] * weight);
    }
  }

  return nodal_forces;
}

/// Consistent nodal forces of a pressure on an 8-node (serendipity) face:
/// corners 0-3, then the midside nodes of edges 01, 12, 23, 30.  The
/// pressure is interpolated bilinearly from the four corner values, as for
/// the 4-node face; 3x3 Gauss points.
std::array<Vec3, 8> integrate_quad8_surface_load(
    const std::array<Vec3, 8> &coords, const std::array<double, 4> &pressures,
    const Model &model, const std::optional<DirectionSpec> &direction,
    const double normal_sign, const std::string &context) {
  static constexpr std::array<std::array<double, 2>, 8> kNodes{
      {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {0, -1}, {1, 0}, {0, 1}, {-1, 0}}};
  const double g = std::sqrt(0.6);
  const std::array<double, 3> pts{-g, 0.0, g};
  const std::array<double, 3> wts{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  std::array<Vec3, 8> nodal_forces{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      const double xi = pts[i];
      const double eta = pts[j];
      std::array<double, 8> N{};
      std::array<double, 8> dxi{};
      std::array<double, 8> deta{};
      for (size_t a = 0; a < 8; ++a) {
        const double cx = kNodes[a][0];
        const double cy = kNodes[a][1];
        if (a < 4) {
          N[a] = 0.25 * (1 + cx * xi) * (1 + cy * eta) * (cx * xi + cy * eta - 1);
          dxi[a] = 0.25 * cx * (1 + cy * eta) * (2 * cx * xi + cy * eta);
          deta[a] = 0.25 * cy * (1 + cx * xi) * (cx * xi + 2 * cy * eta);
        } else if (cx == 0.0) {
          N[a] = 0.5 * (1 - xi * xi) * (1 + cy * eta);
          dxi[a] = -xi * (1 + cy * eta);
          deta[a] = 0.5 * cy * (1 - xi * xi);
        } else {
          N[a] = 0.5 * (1 + cx * xi) * (1 - eta * eta);
          dxi[a] = 0.5 * cx * (1 - eta * eta);
          deta[a] = -eta * (1 + cx * xi);
        }
      }
      const QuadShapeData bilinear = quad_shape_functions(xi, eta);
      Vec3 dx_dxi;
      Vec3 dx_deta;
      Vec3 position;
      for (size_t a = 0; a < 8; ++a) {
        dx_dxi = dx_dxi + coords[a] * dxi[a];
        dx_deta = dx_deta + coords[a] * deta[a];
        position = position + coords[a] * N[a];
      }
      double pressure = 0.0;
      for (size_t a = 0; a < 4; ++a)
        pressure += bilinear.N[a] * pressures[a];
      const Vec3 area_vector = dx_dxi.cross(dx_deta);
      Vec3 traction_measure;
      if (direction) {
        const Vec3 dir_basic = direction_in_basic(model, *direction, position, context);
        traction_measure = scaled(dir_basic, pressure * area_vector.norm());
      } else {
        traction_measure = scaled(area_vector, normal_sign * pressure);
      }
      const double weight = wts[i] * wts[j];
      for (size_t a = 0; a < 8; ++a)
        nodal_forces[a] = nodal_forces[a] + traction_measure * (N[a] * weight);
    }
  }
  return nodal_forces;
}

std::array<Vec3, 8> quad8_face_coords(const ElementData &elem, const Model &model,
                                      const std::vector<int> &face) {
  std::array<Vec3, 8> coords{};
  for (size_t i = 0; i < 8; ++i)
    coords[i] = face_node_position(elem, model, face, i);
  return coords;
}

std::vector<int> reverse_face_order(const std::vector<int> &face) {
  switch (face.size()) {
  case 8: // corners c0..c3, then the midside nodes of c0c1, c1c2, c2c3, c3c0
    return {face[0], face[3], face[2], face[1], face[7], face[6], face[5], face[4]};
  case 3:
    return {face[0], face[2], face[1]};
  case 4:
    return {face[0], face[3], face[2], face[1]};
  case 6:
    return {face[0], face[2], face[1], face[5], face[4], face[3]};
  default:
    throw SolverError(std::format("Unsupported face order size {}", face.size()));
  }
}

std::vector<int> rotate_face_to_first_corner(const std::vector<int> &face,
                                             const int local_corner) {
  if (face.empty())
    return face;

  const size_t corner_count = face_corner_count(face);
  size_t first_pos = corner_count;
  for (size_t i = 0; i < corner_count; ++i) {
    if (face[i] == local_corner) {
      first_pos = i;
      break;
    }
  }

  if (first_pos >= corner_count) {
    throw SolverError(std::format(
        "Requested face corner {} is not part of the selected face",
        local_corner));
  }

  if (first_pos == 0)
    return face;

  if (face.size() == 3) {
    if (first_pos == 1)
      return {face[1], face[2], face[0]};
    return {face[2], face[0], face[1]};
  }

  if (face.size() == 4) {
    return {face[first_pos % 4], face[(first_pos + 1) % 4],
            face[(first_pos + 2) % 4], face[(first_pos + 3) % 4]};
  }

  if (face.size() == 8) {
    std::vector<int> out(8);
    for (size_t i = 0; i < 4; ++i) {
      out[i] = face[(first_pos + i) % 4];
      out[4 + i] = face[4 + (first_pos + i) % 4];
    }
    return out;
  }

  if (face.size() == 6) {
    if (first_pos == 1)
      return {face[1], face[2], face[0], face[4], face[5], face[3]};
    return {face[2], face[0], face[1], face[5], face[3], face[4]};
  }

  throw SolverError(std::format("Unsupported face order size {}", face.size()));
}

std::vector<std::vector<int>> candidate_faces(const ElementData &elem) {
  switch (elem.type) {
  case ElementType::CHEXA8:
    return {
        {0, 1, 2, 3},
        {4, 5, 6, 7},
        {0, 1, 5, 4},
        {1, 2, 6, 5},
        {2, 3, 7, 6},
        {3, 0, 4, 7},
    };
  case ElementType::CHEXA20:
    // Corners as for the CHEXA8, then the midside nodes of the four edges
    // (Nastran order: G9-G12 bottom, G13-G16 vertical, G17-G20 top).
    return {
        {0, 1, 2, 3, 8, 9, 10, 11},
        {4, 5, 6, 7, 16, 17, 18, 19},
        {0, 1, 5, 4, 8, 13, 16, 12},
        {1, 2, 6, 5, 9, 14, 17, 13},
        {2, 3, 7, 6, 10, 15, 18, 14},
        {3, 0, 4, 7, 11, 12, 19, 15},
    };
  case ElementType::CPENTA6:
    return {
        {0, 1, 2},
        {3, 4, 5},
        {0, 1, 4, 3},
        {1, 2, 5, 4},
        {2, 0, 3, 5},
    };
  case ElementType::CPENTA15:
    // Corners as for the CPENTA6, then the midside nodes of the face edges
    // (Nastran order: G7-G9 bottom, G10-G12 vertical, G13-G15 top).
    return {
        {0, 1, 2, 6, 7, 8},
        {3, 4, 5, 12, 13, 14},
        {0, 1, 4, 3, 6, 10, 12, 9},
        {1, 2, 5, 4, 7, 11, 13, 10},
        {2, 0, 3, 5, 8, 9, 14, 11},
    };
  case ElementType::CTETRA4:
    return {
        {0, 1, 2},
        {0, 3, 1},
        {1, 3, 2},
        {0, 2, 3},
    };
  case ElementType::CTETRA10:
    return {
        {0, 1, 2, 4, 5, 6},
        {0, 3, 1, 7, 8, 4},
        {1, 3, 2, 8, 9, 5},
        {0, 2, 3, 6, 9, 7},
    };
  default:
    return {};
  }
}

Vec3 element_centroid(const ElementData &elem, const Model &model) {
  // Omitted midside grids (NodeId{0}) of a CTETRA10/CHEXA20/CPENTA15 are
  // skipped.
  Vec3 centroid;
  int count = 0;
  for (const NodeId nid : elem.nodes) {
    if (is_omitted_grid(nid))
      continue;
    centroid = centroid + model.node(nid).position;
    ++count;
  }
  return centroid * (1.0 / static_cast<double>(count));
}

/// The two face corners (positions in `face`) of face midside node i.
std::array<size_t, 2> face_edge_corners(const std::vector<int> &face, size_t i) {
  const size_t nc = face_corner_count(face);
  return {i - nc, (i - nc + 1) % nc};
}

/// Position of face node i; an omitted midside grid lies at the midpoint of
/// its face edge.
Vec3 face_node_position(const ElementData &elem, const Model &model,
                        const std::vector<int> &face, size_t i) {
  const NodeId nid = elem.nodes[static_cast<size_t>(face[i])];
  if (!is_omitted_grid(nid))
    return model.node(nid).position;
  const auto c = face_edge_corners(face, i);
  return (model.node(elem.nodes[static_cast<size_t>(face[c[0]])]).position +
          model.node(elem.nodes[static_cast<size_t>(face[c[1]])]).position) *
         0.5;
}

Vec3 face_centroid(const ElementData &elem, const Model &model,
                   const std::vector<int> &face) {
  const size_t corner_count = face_corner_count(face);
  Vec3 centroid;
  for (size_t i = 0; i < corner_count; ++i)
    centroid = centroid + model.node(elem.nodes[face[i]]).position;
  return centroid * (1.0 / static_cast<double>(corner_count));
}

Vec3 face_normal_from_corners(const ElementData &elem, const Model &model,
                              const std::vector<int> &face) {
  const Vec3 &x1 = model.node(elem.nodes[face[0]]).position;
  const Vec3 &x2 = model.node(elem.nodes[face[1]]).position;
  const Vec3 &x3 = model.node(elem.nodes[face[2]]).position;
  return (x2 - x1).cross(x3 - x1);
}

std::vector<int> orient_face_outward(const ElementData &elem, const Model &model,
                                     const std::vector<int> &face) {
  std::vector<int> oriented = face;
  const Vec3 normal = face_normal_from_corners(elem, model, oriented);
  const Vec3 inward_hint = element_centroid(elem, model) - face_centroid(elem, model, oriented);
  if (normal.dot(inward_hint) > 0.0)
    oriented = reverse_face_order(oriented);
  return oriented;
}

std::vector<int> select_solid_face(const ElementData &elem, const Model &model,
                                   const Pload4Load &load) {
  const auto faces = candidate_faces(elem);
  if (faces.empty()) {
    throw SolverError(std::format(
        "PLOAD4 element {} uses unsupported solid type", elem.id.value));
  }

  const auto first_face =
      orient_face_outward(elem, model, faces.front());

  if (!load.face_node1 && !load.face_node34)
    return first_face;

  const auto local_index = [&](NodeId g) {
    for (int i = 0; i < static_cast<int>(elem.nodes.size()); ++i)
      if (elem.nodes[static_cast<size_t>(i)] == g)
        return i;
    return -1;
  };

  const bool is_penta =
      elem.type == ElementType::CPENTA6 || elem.type == ElementType::CPENTA15;
  if (is_penta && load.face_node1 && !load.face_node34) {
    // G3/G4 blank: the triangular face (G1-G3 or G4-G6) that has G1.
    const NodeId g1 = *load.face_node1;
    const int local_g1 = local_index(g1);
    if (local_g1 < 0 || local_g1 > 5)
      throw SolverError(std::format(
          "PLOAD4 on CPENTA {}: G1 = {} is not a corner of the element",
          elem.id.value, g1.value));
    const auto &tri = faces[local_g1 < 3 ? 0 : 1];
    return rotate_face_to_first_corner(orient_face_outward(elem, model, tri), local_g1);
  }
  if (!load.face_node1 || !load.face_node34)
    throw SolverError(std::format(
        "PLOAD4 on element {}: the solid face needs both G1 and G3/G4 (only a "
        "triangular CPENTA face leaves G3/G4 blank)",
        elem.id.value));

  if (elem.type == ElementType::CTETRA4 || elem.type == ElementType::CTETRA10) {
    const NodeId g1 = *load.face_node1;
    const NodeId g4 = *load.face_node34;
    std::optional<std::vector<int>> match;

    for (const auto &face : faces) {
      const size_t corner_count = face_corner_count(face);
      bool has_g1 = false;
      bool has_g4 = false;
      for (size_t i = 0; i < corner_count; ++i) {
        if (elem.nodes[face[i]] == g1)
          has_g1 = true;
        if (elem.nodes[face[i]] == g4)
          has_g4 = true;
      }
      if (has_g1 && !has_g4) {
        match = orient_face_outward(elem, model, face);
        break;
      }
    }

    if (!match) {
      throw SolverError(std::format(
          "PLOAD4 on element {} could not resolve face from G1={} and G4={}",
          elem.id.value, g1.value, g4.value));
    }

    const int local_g1 = [&]() {
      for (int i = 0; i < static_cast<int>(elem.nodes.size()); ++i) {
        if (elem.nodes[static_cast<size_t>(i)] == g1)
          return i;
      }
      return -1;
    }();
    return rotate_face_to_first_corner(*match, local_g1);
  }

  const NodeId g1 = *load.face_node1;
  const NodeId g34 = *load.face_node34;

  for (const auto &face : faces) {
    const size_t corner_count = face_corner_count(face);
    if (corner_count != 4)
      continue;

    bool has_g1 = false;
    bool has_g34 = false;
    for (size_t i = 0; i < corner_count; ++i) {
      has_g1 = has_g1 || elem.nodes[face[i]] == g1;
      has_g34 = has_g34 || elem.nodes[face[i]] == g34;
    }
    if (!has_g1 || !has_g34)
      continue;

    std::vector<int> oriented = orient_face_outward(elem, model, face);
    int local_g1 = -1;
    for (int i = 0; i < static_cast<int>(elem.nodes.size()); ++i) {
      if (elem.nodes[static_cast<size_t>(i)] == g1) {
        local_g1 = i;
        break;
      }
    }
    if (local_g1 < 0)
      break;

    oriented = rotate_face_to_first_corner(oriented, local_g1);
    if (elem.nodes[oriented[2]] == g34)
      return oriented;
  }

  throw SolverError(std::format(
      "PLOAD4 on element {} could not resolve face from G1={} and G34={}",
      elem.id.value, g1.value, g34.value));
}

std::array<Vec3, 4> quad_face_coords(const ElementData &elem, const Model &model,
                                     const std::vector<int> &face) {
  std::array<Vec3, 4> coords{};
  for (int i = 0; i < 4; ++i)
    coords[i] = model.node(elem.nodes[face[static_cast<size_t>(i)]]).position;
  return coords;
}

std::array<Vec3, 3> tri3_face_coords(const ElementData &elem, const Model &model,
                                     const std::vector<int> &face) {
  std::array<Vec3, 3> coords{};
  for (int i = 0; i < 3; ++i)
    coords[i] = model.node(elem.nodes[face[static_cast<size_t>(i)]]).position;
  return coords;
}

std::array<Vec3, 6> tri6_face_coords(const ElementData &elem, const Model &model,
                                     const std::vector<int> &face) {
  std::array<Vec3, 6> coords{};
  for (size_t i = 0; i < 6; ++i)
    coords[i] = face_node_position(elem, model, face, i);
  return coords;
}

void add_force_to_node(const DofMap &dof_map, const MpcHandler &mpc_handler,
                       const NodeId node, const Vec3 &force,
                       std::vector<double> &F) {
  std::array<EqIndex, 6> eqs{};
  dof_map.global_indices(node, eqs);
  std::vector<EqIndex> gdofs(eqs.begin(), eqs.end());
  std::array<double, 6> fe{force.x, force.y, force.z, 0.0, 0.0, 0.0};
  mpc_handler.apply_to_force(gdofs, fe, F);
}

std::vector<double> shell_force_vector(const ElementData &elem,
                                       const std::vector<Vec3> &forces) {
  const int ndof = num_dofs_for_element(elem);
  std::vector<double> fe(static_cast<size_t>(ndof), 0.0);
  for (size_t i = 0; i < forces.size(); ++i) {
    fe[6 * i + 0] = forces[i].x;
    fe[6 * i + 1] = forces[i].y;
    fe[6 * i + 2] = forces[i].z;
  }
  return fe;
}

std::vector<double> solid_face_force_vector(const ElementData &elem,
                                            const std::vector<int> &face,
                                            const std::vector<Vec3> &forces) {
  const int ndof = num_dofs_for_element(elem);
  std::vector<double> fe(static_cast<size_t>(ndof), 0.0);
  const auto add = [&](size_t i, const Vec3 &f) {
    const int local = face[i];
    fe[3 * local + 0] += f.x;
    fe[3 * local + 1] += f.y;
    fe[3 * local + 2] += f.z;
  };
  for (size_t i = 0; i < forces.size(); ++i) {
    if (i >= face_corner_count(face) &&
        is_omitted_grid(elem.nodes[static_cast<size_t>(face[i])])) {
      // An omitted midside grid: its shape function is folded into the two
      // corners of its edge, and so is its share of the load.
      for (const size_t c : face_edge_corners(face, i))
        add(c, forces[i] * 0.5);
      continue;
    }
    add(i, forces[i]);
  }
  return fe;
}

void apply_element_force_vector(const ElementData &elem_data, const Model &model,
                                const DofMap &dof_map,
                                const MpcHandler &mpc_handler,
                                const std::vector<double> &fe,
                                std::vector<double> &F) {
  auto elem = make_element(elem_data, model);
  auto gdofs = elem->global_dof_indices(dof_map);
  mpc_handler.apply_to_force(gdofs, fe, F);
}

/// Subtract an element's equivalent nodal load vector from the SPC reaction
/// map (reaction = K u - F), taking only rows that belong to SPC'd DOFs.
void add_spc_element_force(
    const Model &model, const ElementData &elem_data, const std::vector<double> &fe,
    const std::unordered_map<NodeId, std::array<SpcDofState, 6>> &spc,
    std::unordered_map<NodeId, std::array<double, 6>> &react) {
  const auto identity = local_dof_identity(elem_data, model);
  for (size_t li = 0; li < identity.size(); ++li) {
    const auto [nid, comp] = identity[li];
    const auto spc_it = spc.find(nid);
    if (spc_it == spc.end() || !spc_it->second[static_cast<size_t>(comp)].active)
      continue;
    react[nid][static_cast<size_t>(comp)] -= fe[li];
  }
}

/// Subtract a nodal load (translations) at node from the SPC reaction map
/// (reaction = K u - F) if any of its DOFs are SPC'd.
void add_spc_node_force(
    const NodeId node, const Vec3 &force,
    const std::unordered_map<NodeId, std::array<SpcDofState, 6>> &spc,
    std::unordered_map<NodeId, std::array<double, 6>> &react) {
  auto spc_it = spc.find(node);
  if (spc_it == spc.end())
    return;
  for (int d = 0; d < 3; ++d) {
    if (!spc_it->second[static_cast<size_t>(d)].active)
      continue;
    const double v = (d == 0) ? force.x : ((d == 1) ? force.y : force.z);
    react[node][static_cast<size_t>(d)] -= v;
  }
}

Vec3 pload_triangle_force(const std::array<Vec3, 3> &coords,
                          const double pressure) {
  return scaled((coords[1] - coords[0]).cross(coords[2] - coords[0]),
                0.5 * pressure);
}

Vec3 pload_quad_force(const std::array<Vec3, 4> &coords, const double pressure) {
  const Vec3 tri1 =
      pload_triangle_force({coords[0], coords[1], coords[2]}, pressure);
  const Vec3 tri2 =
      pload_triangle_force({coords[0], coords[2], coords[3]}, pressure);
  return tri1 + tri2;
}

} // namespace

// cppcheck-suppress unusedFunction -- called from linear_static.cpp
void LinearStaticSolver::apply_pressure_loads(const Model &model,
                                              const SubCase &sc,
                                              const MpcHandler &mpc_handler,
                                              std::vector<double> &F) {
  const DofMap &dof_map = mpc_handler.full_dof_map();

  std::unordered_map<ElementId, const ElementData *> elements_by_id;
  elements_by_id.reserve(model.elements.size());
  for (const auto &elem : model.elements)
    elements_by_id.emplace(elem.id, &elem);

  for (const auto &[lp, load_scale] : model.loads_for_set(sc.load_set)) {
    std::visit(
        [&](const auto &load) {
          using T = std::decay_t<decltype(load)>;

          if constexpr (std::is_same_v<T, PloadLoad>) {
            if (load.nodes.size() == 3) {
              const std::array<Vec3, 3> coords{
                  model.node(load.nodes[0]).position,
                  model.node(load.nodes[1]).position,
                  model.node(load.nodes[2]).position,
              };
              const Vec3 total_force = pload_triangle_force(coords, load_scale * load.pressure);
              for (NodeId nid : load.nodes)
                add_force_to_node(dof_map, mpc_handler, nid,
                                  scaled(total_force, 1.0 / 3.0), F);
            } else {
              const std::array<Vec3, 4> coords{
                  model.node(load.nodes[0]).position,
                  model.node(load.nodes[1]).position,
                  model.node(load.nodes[2]).position,
                  model.node(load.nodes[3]).position,
              };
              const Vec3 total_force = pload_quad_force(coords, load_scale * load.pressure);
              for (NodeId nid : load.nodes)
                add_force_to_node(dof_map, mpc_handler, nid,
                                  scaled(total_force, 0.25), F);
            }

          } else if constexpr (std::is_same_v<T, Pload1Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD1 references undefined element {}",
                  load.element.value));
            }
            const ElementData &elem = *it->second;
            const LocalFe fe =
                load_scale * compute_pload1_equivalent_load(elem, model, load);
            const std::vector<double> fe_vec(fe.data(), fe.data() + fe.size());
            apply_element_force_vector(elem, model, dof_map, mpc_handler, fe_vec,
                                       F);

          } else if constexpr (std::is_same_v<T, Pload2Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD2 references undefined element {}", load.element.value));
            }
            const ElementData &elem = *it->second;

            if (elem.type == ElementType::CQUAD4) {
              const std::array<Vec3, 4> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
                  model.node(elem.nodes[3]).position,
              };
              const double p = load_scale * load.pressure;
              const std::array<double, 4> pressures{p, p, p, p};
              const auto nodal_forces = integrate_quad_surface_load(
                  coords, pressures, model, std::nullopt, 1.0,
                  std::format("PLOAD2 element {}", elem.id.value));
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              apply_element_force_vector(elem, model, dof_map, mpc_handler,
                                         shell_force_vector(elem, forces), F);
            } else if (elem.type == ElementType::CTRIA3) {
              const std::array<Vec3, 3> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
              };
              const double p = load_scale * load.pressure;
              const std::array<double, 3> pressures{p, p, p};
              const auto nodal_forces = integrate_tri3_surface_load(
                  coords, pressures, model, std::nullopt, 1.0,
                  std::format("PLOAD2 element {}", elem.id.value));
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              apply_element_force_vector(elem, model, dof_map, mpc_handler,
                                         shell_force_vector(elem, forces), F);
            } else {
              throw SolverError(std::format(
                  "PLOAD2 on element {} is only supported for CQUAD4 and CTRIA3",
                  elem.id.value));
            }

          } else if constexpr (std::is_same_v<T, Pload4Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD4 references undefined element {}", load.element.value));
            }
            const ElementData &elem = *it->second;
            const std::optional<DirectionSpec> direction =
                load.use_vector ? std::optional<DirectionSpec>{
                                      DirectionSpec{load.cid, load.direction}}
                                : std::nullopt;
            const std::string context =
                std::format("PLOAD4 element {}", elem.id.value);

            const std::array<double, 4> scaled_pressures{
                load_scale * load.pressures[0], load_scale * load.pressures[1],
                load_scale * load.pressures[2], load_scale * load.pressures[3]};
            if (elem.type == ElementType::CQUAD4) {
              const std::array<Vec3, 4> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
                  model.node(elem.nodes[3]).position,
              };
              const auto nodal_forces = integrate_quad_surface_load(
                  coords, scaled_pressures, model, direction, 1.0, context);
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              apply_element_force_vector(elem, model, dof_map, mpc_handler,
                                         shell_force_vector(elem, forces), F);
            } else if (elem.type == ElementType::CTRIA3) {
              const std::array<Vec3, 3> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
              };
              const std::array<double, 3> tri_pressures{
                  scaled_pressures[0], scaled_pressures[1], scaled_pressures[2]};
              const auto nodal_forces = integrate_tri3_surface_load(
                  coords, tri_pressures, model, direction, 1.0, context);
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              apply_element_force_vector(elem, model, dof_map, mpc_handler,
                                         shell_force_vector(elem, forces), F);
            } else if (is_supported_solid_pressure_element(elem.type)) {
              const std::vector<int> face = select_solid_face(elem, model, load);

              if (face.size() == 4) {
                const auto coords = quad_face_coords(elem, model, face);
                const auto nodal_forces = integrate_quad_surface_load(
                    coords, scaled_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                apply_element_force_vector(
                    elem, model, dof_map, mpc_handler,
                    solid_face_force_vector(elem, face, forces), F);
              } else if (face.size() == 3) {
                const auto coords = tri3_face_coords(elem, model, face);
                const std::array<double, 3> tri_pressures{
                    scaled_pressures[0], scaled_pressures[1], scaled_pressures[2]};
                const auto nodal_forces = integrate_tri3_surface_load(
                    coords, tri_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                apply_element_force_vector(
                    elem, model, dof_map, mpc_handler,
                    solid_face_force_vector(elem, face, forces), F);
              } else if (face.size() == 6) {
                const auto coords = tri6_face_coords(elem, model, face);
                const std::array<double, 3> tri_pressures{
                    scaled_pressures[0], scaled_pressures[1], scaled_pressures[2]};
                const auto nodal_forces = integrate_tri6_surface_load(
                    coords, tri_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                apply_element_force_vector(
                    elem, model, dof_map, mpc_handler,
                    solid_face_force_vector(elem, face, forces), F);
              } else if (face.size() == 8) {
                const auto coords = quad8_face_coords(elem, model, face);
                const auto nodal_forces = integrate_quad8_surface_load(
                    coords, scaled_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                apply_element_force_vector(
                    elem, model, dof_map, mpc_handler,
                    solid_face_force_vector(elem, face, forces), F);
              } else {
                throw SolverError(std::format(
                    "PLOAD4 element {} resolved an unsupported face size {}",
                    elem.id.value, face.size()));
              }
            } else {
              throw SolverError(std::format(
                  "PLOAD4 on element {} uses unsupported element type",
                  elem.id.value));
            }
          }
        },
        *lp);
  }
}

// cppcheck-suppress unusedFunction -- called from linear_static.cpp
void LinearStaticSolver::compute_spc_pressure_loads(
    const Model &model, const SubCase &sc, const DofMap & /*dof_map*/,
    const std::unordered_map<NodeId, std::array<SpcDofState, 6>> &spc,
    std::unordered_map<NodeId, std::array<double, 6>> &react) const {
  std::unordered_map<ElementId, const ElementData *> elements_by_id;
  elements_by_id.reserve(model.elements.size());
  for (const auto &elem : model.elements)
    elements_by_id.emplace(elem.id, &elem);

  for (const auto &[lp, load_scale] : model.loads_for_set(sc.load_set)) {
    std::visit(
        [&](const auto &load) {
          using T = std::decay_t<decltype(load)>;

          if constexpr (std::is_same_v<T, PloadLoad>) {
            const double scale = load_scale * load.pressure;
            if (load.nodes.size() == 3) {
              const std::array<Vec3, 3> coords{
                  model.node(load.nodes[0]).position,
                  model.node(load.nodes[1]).position,
                  model.node(load.nodes[2]).position,
              };
              const Vec3 total_force =
                  pload_triangle_force(coords, scale);
              for (NodeId nid : load.nodes)
                add_spc_node_force(nid, scaled(total_force, 1.0 / 3.0), spc,
                                   react);
            } else {
              const std::array<Vec3, 4> coords{
                  model.node(load.nodes[0]).position,
                  model.node(load.nodes[1]).position,
                  model.node(load.nodes[2]).position,
                  model.node(load.nodes[3]).position,
              };
              const Vec3 total_force = pload_quad_force(coords, scale);
              for (NodeId nid : load.nodes)
                add_spc_node_force(nid, scaled(total_force, 0.25), spc, react);
            }

          } else if constexpr (std::is_same_v<T, Pload1Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD1 references undefined element {}",
                  load.element.value));
            }
            const ElementData &elem = *it->second;
            const LocalFe fe =
                load_scale * compute_pload1_equivalent_load(elem, model, load);
            const std::vector<double> fe_vec(fe.data(), fe.data() + fe.size());
            add_spc_element_force(model, elem, fe_vec, spc, react);

          } else if constexpr (std::is_same_v<T, Pload2Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD2 references undefined element {}",
                  load.element.value));
            }
            const ElementData &elem = *it->second;

            if (elem.type == ElementType::CQUAD4) {
              const std::array<Vec3, 4> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
                  model.node(elem.nodes[3]).position,
              };
              const double p = load_scale * load.pressure;
              const std::array<double, 4> pressures{p, p, p, p};
              const auto nodal_forces = integrate_quad_surface_load(
                  coords, pressures, model, std::nullopt, 1.0,
                  std::format("PLOAD2 element {}", elem.id.value));
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              add_spc_element_force(model, elem, shell_force_vector(elem, forces),
                                    spc, react);
            } else if (elem.type == ElementType::CTRIA3) {
              const std::array<Vec3, 3> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
              };
              const double p = load_scale * load.pressure;
              const std::array<double, 3> pressures{p, p, p};
              const auto nodal_forces = integrate_tri3_surface_load(
                  coords, pressures, model, std::nullopt, 1.0,
                  std::format("PLOAD2 element {}", elem.id.value));
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              add_spc_element_force(model, elem, shell_force_vector(elem, forces),
                                    spc, react);
            } else {
              throw SolverError(std::format(
                  "PLOAD2 on element {} is only supported for CQUAD4 and "
                  "CTRIA3",
                  elem.id.value));
            }

          } else if constexpr (std::is_same_v<T, Pload4Load>) {
            const auto it = elements_by_id.find(load.element);
            if (it == elements_by_id.end()) {
              throw SolverError(std::format(
                  "PLOAD4 references undefined element {}",
                  load.element.value));
            }
            const ElementData &elem = *it->second;
            const std::optional<DirectionSpec> direction =
                load.use_vector
                    ? std::optional<DirectionSpec>{
                          DirectionSpec{load.cid, load.direction}}
                    : std::nullopt;
            const std::string context =
                std::format("PLOAD4 element {}", elem.id.value);

            const std::array<double, 4> scaled_pressures{
                load_scale * load.pressures[0],
                load_scale * load.pressures[1],
                load_scale * load.pressures[2],
                load_scale * load.pressures[3]};
            if (elem.type == ElementType::CQUAD4) {
              const std::array<Vec3, 4> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
                  model.node(elem.nodes[3]).position,
              };
              const auto nodal_forces = integrate_quad_surface_load(
                  coords, scaled_pressures, model, direction, 1.0, context);
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              add_spc_element_force(model, elem, shell_force_vector(elem, forces),
                                    spc, react);
            } else if (elem.type == ElementType::CTRIA3) {
              const std::array<Vec3, 3> coords{
                  model.node(elem.nodes[0]).position,
                  model.node(elem.nodes[1]).position,
                  model.node(elem.nodes[2]).position,
              };
              const std::array<double, 3> tri_pressures{
                  scaled_pressures[0], scaled_pressures[1],
                  scaled_pressures[2]};
              const auto nodal_forces = integrate_tri3_surface_load(
                  coords, tri_pressures, model, direction, 1.0, context);
              const std::vector<Vec3> forces(nodal_forces.begin(),
                                             nodal_forces.end());
              add_spc_element_force(model, elem, shell_force_vector(elem, forces),
                                    spc, react);
            } else if (is_supported_solid_pressure_element(elem.type)) {
              const std::vector<int> face =
                  select_solid_face(elem, model, load);

              if (face.size() == 4) {
                const auto coords = quad_face_coords(elem, model, face);
                const auto nodal_forces = integrate_quad_surface_load(
                    coords, scaled_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                add_spc_element_force(
                    model, elem, solid_face_force_vector(elem, face, forces), spc,
                    react);
              } else if (face.size() == 3) {
                const auto coords = tri3_face_coords(elem, model, face);
                const std::array<double, 3> tri_pressures{
                    scaled_pressures[0], scaled_pressures[1],
                    scaled_pressures[2]};
                const auto nodal_forces = integrate_tri3_surface_load(
                    coords, tri_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                add_spc_element_force(
                    model, elem, solid_face_force_vector(elem, face, forces), spc,
                    react);
              } else if (face.size() == 6) {
                const auto coords = tri6_face_coords(elem, model, face);
                const std::array<double, 3> tri_pressures{
                    scaled_pressures[0], scaled_pressures[1],
                    scaled_pressures[2]};
                const auto nodal_forces = integrate_tri6_surface_load(
                    coords, tri_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                add_spc_element_force(
                    model, elem, solid_face_force_vector(elem, face, forces), spc,
                    react);
              } else if (face.size() == 8) {
                const auto coords = quad8_face_coords(elem, model, face);
                const auto nodal_forces = integrate_quad8_surface_load(
                    coords, scaled_pressures, model, direction, -1.0, context);
                const std::vector<Vec3> forces(nodal_forces.begin(),
                                               nodal_forces.end());
                add_spc_element_force(
                    model, elem, solid_face_force_vector(elem, face, forces), spc,
                    react);
              } else {
                throw SolverError(std::format(
                    "PLOAD4 element {} resolved an unsupported face size {}",
                    elem.id.value, face.size()));
              }
            } else {
              throw SolverError(std::format(
                  "PLOAD4 on element {} uses unsupported element type",
                  elem.id.value));
            }
          }
        },
        *lp);
  }
}

} // namespace vibestran