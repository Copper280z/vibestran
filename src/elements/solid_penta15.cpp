// src/elements/solid_penta15.cpp
// Projected assumed-strain CPENTA15; see include/elements/solid_penta15.hpp.

#include "elements/solid_penta15.hpp"
#include "elements/midside_nodes.hpp"
#include "elements/penta15_shape.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <numeric>
#include <vector>

namespace vibestran {

namespace {

constexpr int kDofs = SolidPenta15::NUM_DOFS;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using BMat = Eigen::Matrix<double, 6, kDofs>;
using Row = Eigen::Matrix<double, 1, kDofs>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Point = std::array<double, 3>;

/// Smallest scaled Jacobian at which a corner is evaluated directly rather
/// than extrapolated (as for the CHEXA20).
constexpr double kMinScaledJacobian = 1.0e-12;

Mat6 isotropic_D(double E, double nu) {
  const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const double mu = E / (2.0 * (1.0 + nu));
  Mat6 D = Mat6::Zero();
  D.topLeftCorner<3, 3>().setConstant(lam);
  for (int i = 0; i < 3; ++i) {
    D(i, i) = lam + 2.0 * mu;
    D(i + 3, i + 3) = mu;
  }
  return D;
}

/// The 7-point degree-5 triangle rule x the 3-point Gauss rule in zeta:
/// (L1, L2, zeta) and weights (the reference wedge has volume 1).
struct Rule {
  std::vector<Point> points;
  std::vector<double> weights;
};

Rule wedge_rule() {
  const double r = std::sqrt(15.0);
  const double a1 = (6.0 - r) / 21.0, a2 = (6.0 + r) / 21.0;
  const double w1 = (155.0 - r) / 2400.0, w2 = (155.0 + r) / 2400.0;
  const std::array<std::array<double, 3>, 7> tri{{{1.0 / 3.0, 1.0 / 3.0, 9.0 / 80.0},
                                                  {a1, a1, w1},
                                                  {1.0 - 2.0 * a1, a1, w1},
                                                  {a1, 1.0 - 2.0 * a1, w1},
                                                  {a2, a2, w2},
                                                  {1.0 - 2.0 * a2, a2, w2},
                                                  {a2, 1.0 - 2.0 * a2, w2}}};
  const double g = std::sqrt(0.6);
  const std::array<double, 3> zp{-g, 0.0, g};
  const std::array<double, 3> zw{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  Rule rule;
  for (std::size_t k = 0; k < 3; ++k)
    for (const auto &t : tri) {
      rule.points.push_back({t[0], t[1], zp[k]});
      rule.weights.push_back(t[2] * zw[k]);
    }
  return rule;
}

/// J(i, j) = dx_j / dxi_i at a point, and the shape data.
struct PointGeometry {
  Point xi{};
  Penta15ShapeData sd;
  Eigen::Matrix3d J;
  Eigen::Matrix3d Jinv; // Jinv(k, p) = dxi_p / dx_k
  double detJ{0.0};
};

/// Shape functions with each omitted midside grid folded into its corners.
Penta15ShapeData folded_shape(const std::array<NodeId, 15> &nodes, const Point &xi) {
  Penta15ShapeData sd = penta15_shape_functions(xi[0], xi[1], xi[2]);
  fold_omitted_midside(nodes, kPenta15Edges, sd.N);
  for (std::size_t k = 0; k < 3; ++k) {
    std::array<double, 15> d{};
    for (std::size_t a = 0; a < 15; ++a)
      d[a] = sd.dN[a][k];
    fold_omitted_midside(nodes, kPenta15Edges, d);
    for (std::size_t a = 0; a < 15; ++a)
      sd.dN[a][k] = d[a];
  }
  return sd;
}

PointGeometry point_geometry(const std::array<Eigen::Vector3d, 15> &X,
                             const std::array<NodeId, 15> &nodes, const Point &xi) {
  PointGeometry p;
  p.xi = xi;
  p.sd = folded_shape(nodes, xi);
  p.J.setZero();
  for (std::size_t a = 0; a < 15; ++a)
    for (int i = 0; i < 3; ++i)
      p.J.row(i) += p.sd.dN[a][static_cast<std::size_t>(i)] * X[a].transpose();
  p.detJ = p.J.determinant();
  p.Jinv = p.J.inverse();
  return p;
}

/// det(J) / (|g1| |g2| |g3|), times the element's orientation (+-1).
double scaled_jacobian(const PointGeometry &p, double orientation) {
  const double rows = p.J.row(0).norm() * p.J.row(1).norm() * p.J.row(2).norm();
  return rows > 0.0 ? orientation * p.detJ / rows : 0.0;
}

/// Compatible strain-displacement matrix (xx yy zz xy yz zx, engineering).
BMat compatible_B(const PointGeometry &p) {
  BMat B = BMat::Zero();
  for (int a = 0; a < 15; ++a) {
    const auto &d = p.sd.dN[static_cast<std::size_t>(a)];
    const Eigen::Vector3d g = p.Jinv * Eigen::Vector3d(d[0], d[1], d[2]);
    const int c = 3 * a;
    B(0, c) = g(0);
    B(1, c + 1) = g(1);
    B(2, c + 2) = g(2);
    B(3, c) = g(1);
    B(3, c + 1) = g(0);
    B(4, c + 1) = g(2);
    B(4, c + 2) = g(1);
    B(5, c) = g(2);
    B(5, c + 2) = g(0);
  }
  return B;
}

/// Cartesian engineering strains -> covariant components (e11, e22, e33,
/// 2 e12, 2 e23, 2 e31), e_ij = g_i.eps.g_j with g_i = J.row(i).
Mat6 covariant_transform(const Eigen::Matrix3d &J) {
  static constexpr std::array<std::array<int, 2>, 6> kPairs{
      {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {1, 2}, {2, 0}}};
  Mat6 T;
  for (std::size_t r = 0; r < 6; ++r) {
    const Eigen::Vector3d a = J.row(kPairs[r][0]).transpose();
    const Eigen::Vector3d b = J.row(kPairs[r][1]).transpose();
    const double f = r < 3 ? 1.0 : 2.0;
    for (std::size_t c = 0; c < 6; ++c) {
      const int k = kPairs[c][0], l = kPairs[c][1];
      // Strain tensor of a unit engineering component c.
      const double v = c < 3 ? a(k) * b(k) : 0.5 * (a(k) * b(l) + a(l) * b(k));
      T(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = f * v;
    }
  }
  return T;
}

/// A polynomial space in (L1, L2, zeta) as exponent triples.
using Space = std::vector<std::array<int, 3>>;

/// P_d(L1, L2) x {1, zeta, .., zeta^z}.
Space wedge_space(int d, int z) {
  Space s;
  for (int a = 0; a <= d; ++a)
    for (int b = 0; a + b <= d; ++b)
      for (int c = 0; c <= z; ++c)
        s.push_back({a, b, c});
  return s;
}

/// M: the in-plane strain space of an affine wedge.
Space membrane_space() {
  Space s = wedge_space(1, 1);
  s.push_back({0, 0, 2});
  return s;
}

Eigen::VectorXd evaluate(const Space &s, const Point &xi) {
  Eigen::VectorXd v(static_cast<Eigen::Index>(s.size()));
  for (std::size_t m = 0; m < s.size(); ++m)
    v(static_cast<Eigen::Index>(m)) = std::pow(xi[0], s[m][0]) * std::pow(xi[1], s[m][1]) *
                                      std::pow(xi[2], s[m][2]);
  return v;
}

/// det(J)-weighted L2 projection onto a space: coefficients (m x 45) of the
/// projection of a row field given at the integration points.
class Projection {
public:
  Projection(Space space, const std::vector<PointGeometry> &gps, const std::vector<double> &w,
             ElementId eid)
      : space_(std::move(space)), w_(w) {
    const auto m = static_cast<Eigen::Index>(space_.size());
    Eigen::MatrixXd W = Eigen::MatrixXd::Zero(m, m);
    S_.reserve(gps.size());
    for (std::size_t g = 0; g < gps.size(); ++g) {
      S_.push_back(evaluate(space_, gps[g].xi));
      W += w[g] * S_.back() * S_.back().transpose();
    }
    llt_.compute(W);
    if (llt_.info() != Eigen::Success)
      throw SolverError(std::format(
          "CPENTA15 {}: assumed-strain projection matrix ({} functions) is not positive "
          "definite; the element is degenerate",
          eid.value, space_.size()));
  }

  /// Coefficients of the projection of field rows f_g (one row per point).
  [[nodiscard]] Eigen::MatrixXd coefficients(const std::vector<Row> &f) const {
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(space_.size()), kDofs);
    for (std::size_t g = 0; g < f.size(); ++g)
      R += w_[g] * S_[g] * f[g];
    return llt_.solve(R);
  }

  [[nodiscard]] Row at(const Eigen::MatrixXd &coef, const Point &xi) const {
    return evaluate(space_, xi).transpose() * coef;
  }

private:
  Space space_;
  std::vector<Eigen::VectorXd> S_;
  std::vector<double> w_;
  Eigen::LLT<Eigen::MatrixXd> llt_;
};

Vec6 thermal_strain(const Penta15ShapeData &sd, std::span<const double> temperatures,
                    double t_ref, double alpha) {
  Vec6 e = Vec6::Zero();
  if (temperatures.empty() || alpha == 0.0)
    return e;
  double T = 0.0;
  for (std::size_t a = 0; a < 15; ++a)
    T += sd.N[a] * temperatures[a];
  e.head<3>().setConstant(alpha * (T - t_ref));
  return e;
}

/// Which projection each covariant component uses: membrane (11, 22, 12)
/// and transverse shear (23, 31) onto M, the thickness strain 33 onto Z.
enum Proj : std::size_t { kM = 0, kZ = 1, kL = 2 };
constexpr std::array<std::size_t, 6> kComponentProjection{kM, kM, kZ, kM, kM, kM};

/// The element's strain operator, built once per call.
class StrainOperator {
public:
  StrainOperator(ElementId eid, const std::array<NodeId, 15> &nodes, const Model &model,
                 const PSolid &ps, bool assumed)
      : eid_(eid), assumed_(assumed), nodes_(nodes) {
    const auto pos = quadratic_solid_positions(model, nodes, kPenta15Edges);
    for (std::size_t a = 0; a < 15; ++a)
      X_[a] = Eigen::Vector3d(pos[a].x, pos[a].y, pos[a].z);
    const Mat1 &mat = model.material(ps.mid);
    D_ = isotropic_D(mat.E, mat.nu);
    alpha_ = mat.A;
    rho_ = mat.rho;

    // Either handedness is accepted: with G1-G2-G3 clockwise seen from
    // G4-G6 the Jacobian is negative throughout, and |det J| gives the same
    // element as the mirrored numbering.  A sign change inside the element
    // means it is folded or collapsed.
    const Rule rule = wedge_rule();
    std::transform(rule.points.begin(), rule.points.end(), std::back_inserter(gps_),
                   [&](const Point &xi) { return point_geometry(X_, nodes_, xi); });
    orientation_ = gps_.front().detJ < 0.0 ? -1.0 : 1.0;
    for (std::size_t g = 0; g < gps_.size(); ++g) {
      const PointGeometry &p = gps_[g];
      if (!(orientation_ * p.detJ > 0.0))
        throw SolverError(std::format(
            "CPENTA15 {}: Jacobian {:.6g} at integration point (L1 {:.4f}, L2 {:.4f}, "
            "zeta {:.4f}) has a different sign from {:.6g} at the first point; the element "
            "is folded, collapsed or too distorted",
            eid.value, p.detJ, p.xi[0], p.xi[1], p.xi[2], gps_.front().detJ));
      w_.push_back(rule.weights[g] * orientation_ * p.detJ);
      B_.push_back(compatible_B(p));
    }
    volume_ = std::accumulate(w_.begin(), w_.end(), 0.0);
    if (assumed_)
      build_assumed();
    else
      bbar_ = B_;
  }

  [[nodiscard]] const std::vector<BMat> &integration_operators() const { return bbar_; }
  [[nodiscard]] const std::vector<PointGeometry> &integration_points() const { return gps_; }
  [[nodiscard]] const std::vector<double> &weights() const { return w_; }
  [[nodiscard]] const Mat6 &D() const { return D_; }
  [[nodiscard]] double alpha() const { return alpha_; }
  [[nodiscard]] double rho() const { return rho_; }
  /// +1, or -1 for the mirrored numbering (negative Jacobian).
  [[nodiscard]] double orientation() const { return orientation_; }
  /// Geometry and folded shape functions at a natural point.
  [[nodiscard]] PointGeometry geometry(const Point &xi) const {
    return point_geometry(X_, nodes_, xi);
  }

  /// Strain operator at an arbitrary natural point (positive Jacobian).
  [[nodiscard]] BMat at(const PointGeometry &p) const {
    if (!assumed_)
      return compatible_B(p);
    const BMat Bs = Bm_ + deviation(p) - Dmean_;
    return dilatation_projected(Bs, p.xi);
  }

private:
  /// A(B - Bm) at a point from the stored projection coefficients.
  [[nodiscard]] BMat deviation(const PointGeometry &p) const {
    BMat nat;
    for (std::size_t r = 0; r < 6; ++r)
      nat.row(static_cast<Eigen::Index>(r)) =
          proj_[kComponentProjection[r]].at(coef_[r], p.xi);
    return covariant_transform(p.J).partialPivLu().solve(nat);
  }

  [[nodiscard]] BMat dilatation_projected(const BMat &Bs, const Point &xi) const {
    const Row d = Bs.row(0) + Bs.row(1) + Bs.row(2);
    const Row dp = proj_[kL].at(vol_coef_, xi);
    BMat out = Bs;
    for (int r = 0; r < 3; ++r)
      out.row(r) += (dp - d) / 3.0;
    return out;
  }

  void build_assumed() {
    proj_.emplace_back(membrane_space(), gps_, w_, eid_);
    proj_.emplace_back(wedge_space(2, 1), gps_, w_, eid_);
    proj_.emplace_back(wedge_space(1, 1), gps_, w_, eid_);

    Bm_.setZero();
    for (std::size_t g = 0; g < gps_.size(); ++g)
      Bm_ += w_[g] * B_[g];
    Bm_ /= volume_;

    // Covariant components of B - Bm at each point, projected per component.
    std::array<std::vector<Row>, 6> rows;
    for (std::size_t g = 0; g < gps_.size(); ++g) {
      const BMat nat = covariant_transform(gps_[g].J) * (B_[g] - Bm_);
      for (std::size_t r = 0; r < 6; ++r)
        rows[r].push_back(nat.row(static_cast<Eigen::Index>(r)));
    }
    for (std::size_t r = 0; r < 6; ++r)
      coef_[r] = proj_[kComponentProjection[r]].coefficients(rows[r]);

    // Zero-mean correction.
    std::vector<BMat> dev;
    dev.reserve(gps_.size());
    Dmean_.setZero();
    for (std::size_t g = 0; g < gps_.size(); ++g) {
      dev.push_back(deviation(gps_[g]));
      Dmean_ += w_[g] * dev.back();
    }
    Dmean_ /= volume_;

    std::vector<BMat> Bs;
    std::vector<Row> vol;
    for (std::size_t g = 0; g < gps_.size(); ++g) {
      Bs.push_back(Bm_ + dev[g] - Dmean_);
      vol.push_back(Bs.back().row(0) + Bs.back().row(1) + Bs.back().row(2));
    }
    vol_coef_ = proj_[kL].coefficients(vol);
    bbar_.clear();
    for (std::size_t g = 0; g < gps_.size(); ++g)
      bbar_.push_back(dilatation_projected(Bs[g], gps_[g].xi));
  }

  ElementId eid_;
  bool assumed_;
  std::array<NodeId, 15> nodes_;
  std::array<Eigen::Vector3d, 15> X_;
  Mat6 D_;
  double alpha_{0.0};
  double rho_{0.0};
  double volume_{0.0};
  double orientation_{1.0};
  std::vector<PointGeometry> gps_;
  std::vector<double> w_;
  std::vector<BMat> B_;
  std::vector<BMat> bbar_;
  // Assumed-strain data: projections onto M, Z and L.
  std::vector<Projection> proj_;
  BMat Bm_{BMat::Zero()};
  BMat Dmean_{BMat::Zero()};
  std::array<Eigen::MatrixXd, 6> coef_;
  Eigen::MatrixXd vol_coef_;
};

} // namespace

SolidPenta15::SolidPenta15(ElementId eid, PropertyId pid, std::array<NodeId, NUM_NODES> node_ids,
                           const Model &model)
    : eid_(eid), pid_(pid), nodes_(node_ids), model_(model) {
  const auto &prop = model_.property(pid_);
  if (!std::holds_alternative<PSolid>(prop))
    throw SolverError(
        std::format("CPENTA15 {}: property {} is not a PSOLID", eid_.value, pid_.value));
  const PSolid &ps = std::get<PSolid>(prop);
  formulation_ =
      ps.isop == SolidFormulation::Full ? Formulation::Full : Formulation::AssumedStrain;
}

LocalKe SolidPenta15::stiffness_matrix() const {
  const StrainOperator op(eid_, nodes_, model_, std::get<PSolid>(model_.property(pid_)),
                          formulation_ == Formulation::AssumedStrain);
  Eigen::Matrix<double, kDofs, kDofs> K = Eigen::Matrix<double, kDofs, kDofs>::Zero();
  const auto &Bb = op.integration_operators();
  for (std::size_t g = 0; g < Bb.size(); ++g)
    K.noalias() += op.weights()[g] * Bb[g].transpose() * (op.D() * Bb[g]);
  return 0.5 * (K + K.transpose());
}

LocalKe SolidPenta15::mass_matrix() const {
  const StrainOperator op(eid_, nodes_, model_, std::get<PSolid>(model_.property(pid_)),
                          false);
  LocalKe M = LocalKe::Zero(NUM_DOFS, NUM_DOFS);
  if (op.rho() == 0.0)
    return M;
  const auto &gps = op.integration_points();
  for (std::size_t g = 0; g < gps.size(); ++g)
    for (std::size_t a = 0; a < 15; ++a)
      for (std::size_t b = 0; b < 15; ++b) {
        const double v = op.rho() * gps[g].sd.N[a] * gps[g].sd.N[b] * op.weights()[g];
        for (int d = 0; d < 3; ++d)
          M(3 * static_cast<Eigen::Index>(a) + d, 3 * static_cast<Eigen::Index>(b) + d) += v;
      }
  return M;
}

LocalFe SolidPenta15::thermal_load(std::span<const double> temperatures, double t_ref) const {
  const StrainOperator op(eid_, nodes_, model_, std::get<PSolid>(model_.property(pid_)),
                          formulation_ == Formulation::AssumedStrain);
  LocalFe f = LocalFe::Zero(NUM_DOFS);
  if (op.alpha() == 0.0 || temperatures.empty())
    return f;
  if (temperatures.size() != NUM_NODES)
    throw SolverError(std::format("CPENTA15 {}: thermal load needs {} temperatures, got {}",
                                  eid_.value, NUM_NODES, temperatures.size()));
  const auto &Bb = op.integration_operators();
  for (std::size_t g = 0; g < Bb.size(); ++g)
    f += op.weights()[g] * Bb[g].transpose() *
         (op.D() *
          thermal_strain(op.integration_points()[g].sd, temperatures, t_ref, op.alpha()));
  return f;
}

std::array<SolidPenta15::PointResponse, 7>
SolidPenta15::recover(std::span<const double> displacements,
                      std::span<const double> temperatures, double t_ref) const {
  if (displacements.size() != NUM_DOFS)
    throw SolverError(std::format("CPENTA15 {}: recovery needs {} displacements, got {}",
                                  eid_.value, NUM_DOFS, displacements.size()));
  if (!temperatures.empty() && temperatures.size() != NUM_NODES)
    throw SolverError(std::format("CPENTA15 {}: recovery needs {} temperatures, got {}",
                                  eid_.value, NUM_NODES, temperatures.size()));
  const StrainOperator op(eid_, nodes_, model_, std::get<PSolid>(model_.property(pid_)),
                          formulation_ == Formulation::AssumedStrain);
  const Eigen::Map<const Eigen::Matrix<double, kDofs, 1>> u(displacements.data());

  std::array<Point, 7> points{};
  points[0] = {1.0 / 3.0, 1.0 / 3.0, 0.0};
  for (std::size_t c = 0; c < 6; ++c)
    points[c + 1] = kPenta15Nodes[c];
  std::array<PointResponse, 7> out;
  for (std::size_t k = 0; k < points.size(); ++k) {
    const PointGeometry p = op.geometry(points[k]);
    Vec6 e;
    if (scaled_jacobian(p, op.orientation()) > kMinScaledJacobian) {
      e = op.at(p) * u;
    } else {
      // Linear extrapolation from the 3x2 Gauss points: triangle point i at
      // L_i = 2/3 (the others 1/6) has the weight 2 L_i - 1/3.
      const std::array<double, 3> L{p.xi[0], p.xi[1], 1.0 - p.xi[0] - p.xi[1]};
      const double g = 1.0 / std::sqrt(3.0);
      e = Vec6::Zero();
      for (std::size_t i = 0; i < 3; ++i) {
        std::array<double, 3> Lg{1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0};
        Lg[i] = 2.0 / 3.0;
        for (const double s : {-1.0, 1.0}) {
          const double w = (2.0 * L[i] - 1.0 / 3.0) * 0.5 * (1.0 + s * p.xi[2] / g);
          e += w * (op.at(op.geometry({Lg[0], Lg[1], s * g})) * u);
        }
      }
    }
    out[k].strain = e;
    out[k].stress = op.D() * (e - thermal_strain(p.sd, temperatures, t_ref, op.alpha()));
  }
  return out;
}

std::vector<Eigen::Matrix<double, 6, SolidPenta15::NUM_DOFS>>
SolidPenta15::integration_point_strain_operators() const {
  const StrainOperator op(eid_, nodes_, model_, std::get<PSolid>(model_.property(pid_)),
                          formulation_ == Formulation::AssumedStrain);
  return op.integration_operators();
}

std::vector<EqIndex> SolidPenta15::global_dof_indices(const DofMap &dof_map) const {
  std::vector<EqIndex> idx;
  idx.reserve(NUM_DOFS);
  for (NodeId n : nodes_)
    for (int d = 0; d < 3; ++d)
      idx.push_back(dof_map.eq_index(n, d));
  return idx;
}

} // namespace vibestran
