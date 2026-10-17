// tests/unit/test_solid_penta15.cpp
// Element-level tests of the projected assumed-strain CPENTA15
// (solid_penta15.hpp): shape functions, rank, exact constant strain and
// constant-stress consistency on curved distorted shapes, invariance under
// rotation and the twelve numberings of a wedge, free thermal expansion,
// mass, omitted midside grids, recovery at a singular (quarter-point)
// corner, and a folded element.  The benchmark-level checks (thin curved
// shells, patch, Lame, MSC comparison) are in
// tests/integration/test_penta15_reference.cpp.

#include <gtest/gtest.h>
#include "elements/penta15_shape.hpp"
#include "elements/solid_penta15.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <random>

using namespace vibestran;

namespace {

using Shape = std::array<Eigen::Vector3d, 15>;
using Mat45 = Eigen::Matrix<double, 45, 45>;
using Vec45 = Eigen::Matrix<double, 45, 1>;

/// The parent wedge: x = (L1, L2, zeta).
Shape parent() {
  Shape X;
  for (std::size_t a = 0; a < 15; ++a)
    X[a] = Eigen::Vector3d(kPenta15Nodes[a][0], kPenta15Nodes[a][1], kPenta15Nodes[a][2]);
  return X;
}

/// The image of the parent wedge under a map of the natural point.
template <class F> Shape mapped(F f) {
  Shape X;
  for (std::size_t a = 0; a < 15; ++a)
    X[a] = f(kPenta15Nodes[a][0], kPenta15Nodes[a][1], kPenta15Nodes[a][2]);
  return X;
}

/// Randomly distorted, with curved, off-centre midside nodes.
Shape curved_distorted() {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Shape X = mapped([](double L1, double L2, double z) {
    return Eigen::Vector3d(2.0 * L1 + 0.4 * L2, 1.7 * L2 + 0.2 * L1, 0.6 * (z + 1.0));
  });
  for (std::size_t a = 0; a < 15; ++a)
    for (int k = 0; k < 3; ++k)
      X[a](k) += (a < 6 ? 0.06 : 0.15) * u(rng);
  return X;
}

/// A cylindrical shell segment like the split pinched-cylinder elements:
/// R = 10, t = 0.04, 0.2 rad by 2 (aspect ratio about 50).
Shape shell_segment() {
  return mapped([](double L1, double L2, double z) {
    const double th = 0.2 * (L1 + 0.5 * L2), r = 10.0 + 0.02 * z;
    return Eigen::Vector3d(r * std::cos(th), -2.0 * L2, r * std::sin(th));
  });
}

Model penta_model(const Shape &X, double nu = 0.3, SolidFormulation isop = SolidFormulation::EAS,
                  double alpha = 0.0) {
  Model m;
  for (std::size_t a = 0; a < 15; ++a) {
    GridPoint g;
    g.id = NodeId{static_cast<int>(a) + 1};
    g.position = Vec3{X[a](0), X[a](1), X[a](2)};
    m.nodes[g.id] = g;
  }
  Mat1 mat;
  mat.id = MaterialId{1};
  mat.E = 1.0e6;
  mat.nu = nu;
  mat.G = mat.E / (2.0 * (1.0 + nu));
  mat.rho = 3.0;
  mat.A = alpha;
  m.materials[mat.id] = mat;
  PSolid ps;
  ps.pid = PropertyId{1};
  ps.mid = MaterialId{1};
  ps.isop = isop;
  ps.integration_order = 3;
  m.properties[ps.pid] = ps;
  return m;
}

using Order = std::array<int, 15>;

SolidPenta15 element(const Model &m, const Order &order) {
  std::array<NodeId, 15> n{NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
                           NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
                           NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}};
  for (std::size_t i = 0; i < 15; ++i)
    n[i] = NodeId{order[i]};
  return SolidPenta15(ElementId{1}, PropertyId{1}, n, m);
}

Order identity_order() {
  Order o{};
  for (int i = 0; i < 15; ++i)
    o[static_cast<std::size_t>(i)] = i + 1;
  return o;
}

SolidPenta15 element(const Model &m) { return element(m, identity_order()); }

/// Orthonormal basis of the six rigid-body motions of the shape.
Eigen::Matrix<double, 45, 6> rigid_modes(const Shape &X) {
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  const Eigen::Vector3d c = std::accumulate(X.begin(), X.end(), zero) / 15.0;
  Eigen::Matrix<double, 45, 6> R = Eigen::Matrix<double, 45, 6>::Zero();
  for (std::size_t a = 0; a < 15; ++a) {
    const auto r = static_cast<Eigen::Index>(3 * a);
    for (int k = 0; k < 3; ++k) {
      R(r + k, k) = 1.0;
      R.block<3, 1>(r, 3 + k) = Eigen::Vector3d::Unit(k).cross(X[a] - c);
    }
  }
  return Eigen::HouseholderQR<Eigen::Matrix<double, 45, 6>>(R).householderQ() *
         Eigen::Matrix<double, 45, 6>::Identity();
}

/// The 39 non-rigid eigenvalues of K, in ascending order.
Eigen::VectorXd deformation_spectrum(const Mat45 &K, const Shape &X) {
  const auto Q = rigid_modes(X);
  const Mat45 P = Mat45::Identity() - Q * Q.transpose();
  const Eigen::SelfAdjointEigenSolver<Mat45> es(P * K * P);
  return es.eigenvalues().tail(39);
}

Vec45 linear_field(const Shape &X, const Eigen::Matrix3d &A) {
  Vec45 u;
  for (std::size_t a = 0; a < 15; ++a)
    u.segment<3>(static_cast<Eigen::Index>(3 * a)) = A * X[a];
  return u;
}

/// Engineering Voigt strain (xx yy zz xy yz zx) of the symmetric part of A.
Eigen::Matrix<double, 6, 1> voigt(const Eigen::Matrix3d &A) {
  const Eigen::Matrix3d e = 0.5 * (A + A.transpose());
  Eigen::Matrix<double, 6, 1> v;
  v << e(0, 0), e(1, 1), e(2, 2), 2 * e(0, 1), 2 * e(1, 2), 2 * e(2, 0);
  return v;
}

std::vector<Eigen::Matrix3d> constant_strain_fields() {
  std::vector<Eigen::Matrix3d> out;
  for (int i = 0; i < 3; ++i)
    for (int j = i; j < 3; ++j) {
      Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
      A(i, j) = 1e-3;
      A(j, i) = 1e-3;
      out.push_back(A);
    }
  return out;
}

/// Grid order of the element whose corner c is corner p[c] of the original
/// one (midside grids follow their edges), as 1-based grid ids.
Order renumbered(const std::array<int, 6> &p) {
  Order o{};
  for (std::size_t c = 0; c < 6; ++c)
    o[c] = p[c] + 1;
  for (std::size_t k = 0; k < 9; ++k) {
    const int a = p[static_cast<std::size_t>(kPenta15Edges[k][0])];
    const int b = p[static_cast<std::size_t>(kPenta15Edges[k][1])];
    for (std::size_t j = 0; j < 9; ++j)
      if ((kPenta15Edges[j][0] == a && kPenta15Edges[j][1] == b) ||
          (kPenta15Edges[j][0] == b && kPenta15Edges[j][1] == a))
        o[6 + k] = static_cast<int>(7 + j);
  }
  return o;
}

/// The twelve numberings of a wedge: three rotations of the triangle, times
/// swapping the triangles, times mirroring (the last six reverse the
/// orientation, so their Jacobian is negative).
std::vector<std::array<int, 6>> all_numberings() {
  std::vector<std::array<int, 6>> out;
  for (int mirror = 0; mirror < 2; ++mirror)
    for (int rot = 0; rot < 3; ++rot)
      for (int flip = 0; flip < 2; ++flip) {
        std::array<int, 3> t{rot % 3, (rot + 1) % 3, (rot + 2) % 3};
        if (mirror != flip)
          std::swap(t[1], t[2]);
        const int lo = flip ? 3 : 0, hi = flip ? 0 : 3;
        out.push_back({t[0] + lo, t[1] + lo, t[2] + lo, t[0] + hi, t[1] + hi, t[2] + hi});
      }
  return out;
}

} // namespace

TEST(SolidPenta15, ShapeFunctionsInterpolateTheGridsWithConsistentDerivatives) {
  // N_a(xi_b) = delta_ab, the functions sum to one, reproduce the natural
  // coordinates (isoparametric completeness), and their derivatives match
  // central differences at an interior point.
  for (std::size_t b = 0; b < 15; ++b) {
    const auto &x = kPenta15Nodes[b];
    const auto s = penta15_shape_functions(x[0], x[1], x[2]);
    for (std::size_t a = 0; a < 15; ++a)
      EXPECT_NEAR(s.N[a], a == b ? 1.0 : 0.0, 1e-14) << a << " at " << b;
  }
  const double L1 = 0.27, L2 = 0.41, z = -0.33, h = 1e-6;
  const auto s = penta15_shape_functions(L1, L2, z);
  std::array<double, 3> recon{};
  double sum = 0.0;
  for (std::size_t a = 0; a < 15; ++a) {
    sum += s.N[a];
    for (std::size_t k = 0; k < 3; ++k)
      recon[k] += s.N[a] * kPenta15Nodes[a][k];
  }
  EXPECT_NEAR(sum, 1.0, 1e-14);
  EXPECT_NEAR(recon[0], L1, 1e-14);
  EXPECT_NEAR(recon[1], L2, 1e-14);
  EXPECT_NEAR(recon[2], z, 1e-14);
  const std::array<std::array<double, 3>, 3> step{{{h, 0, 0}, {0, h, 0}, {0, 0, h}}};
  for (std::size_t k = 0; k < 3; ++k) {
    const auto p = penta15_shape_functions(L1 + step[k][0], L2 + step[k][1], z + step[k][2]);
    const auto m = penta15_shape_functions(L1 - step[k][0], L2 - step[k][1], z - step[k][2]);
    for (std::size_t a = 0; a < 15; ++a)
      EXPECT_NEAR(s.dN[a][k], (p.N[a] - m.N[a]) / (2 * h), 1e-8) << a << " d" << k;
  }
}

TEST(SolidPenta15, HasOnlyTheSixRigidBodyZeroModes) {
  // Rigid motions give zero force to round-off, and no deformation mode is
  // soft compared with the standard element.  A spurious mode would show as
  // an eigenvalue ratio near 0 (round-off): the 3-point x 2-point rule has
  // three.  The ratio is legitimately small where the standard element
  // locks: 0.017 on the thin shell segment at nu = 0.3 (bending), about
  // 3e-3 everywhere at nu = 0.4999 (volume, relieved by the B-bar); 0.24 or
  // more otherwise.  A floor of 1e-3 keeps a margin above those while being
  // twelve orders above a mechanism.  Shapes:
  // parent, curved distorted, 20:20:1 needle, 20:20:1 slab, sheared prism
  // and a thin cylindrical shell segment.
  const std::vector<std::pair<const char *, Shape>> shapes{
      {"parent", parent()},
      {"curved-distorted", curved_distorted()},
      {"needle", mapped([](double L1, double L2, double z) {
         return Eigen::Vector3d(0.05 * L1, 0.05 * L2, z);
       })},
      {"slab", mapped([](double L1, double L2, double z) {
         return Eigen::Vector3d(10.0 * L1, 10.0 * L2 + 2.0 * L1, 0.5 * z);
       })},
      {"sheared prism", mapped([](double L1, double L2, double z) {
         return Eigen::Vector3d(L1 + 0.3 * L2 + 0.4 * z, L2 + 0.2 * z, 0.7 * z);
       })},
      {"shell segment", shell_segment()}};
  for (const auto &[name, X] : shapes)
    for (double nu : {0.3, 0.4999}) {
      const Mat45 K = element(penta_model(X, nu)).stiffness_matrix();
      const Mat45 Kfull = element(penta_model(X, nu, SolidFormulation::Full)).stiffness_matrix();
      EXPECT_LT((K * rigid_modes(X)).cwiseAbs().maxCoeff(), 1e-13 * K.cwiseAbs().maxCoeff())
          << name << " nu " << nu;
      const Eigen::VectorXd ev = deformation_spectrum(K, X);
      const Eigen::VectorXd evf = deformation_spectrum(Kfull, X);
      EXPECT_GT((ev.array() / evf.array()).minCoeff(), 1e-3) << name << " nu " << nu;
    }
}

TEST(SolidPenta15, ConstantStrainIsExactEverywhereOnCurvedDistortedShapes) {
  // The patch test at element level: every linear field gives its constant
  // strain at all 21 integration points and at the centre and corners,
  // with curved, off-centre midside nodes, for both formulations.
  for (const Shape &X : {curved_distorted(), shell_segment()})
    for (SolidFormulation f : {SolidFormulation::EAS, SolidFormulation::Full}) {
      const Model m = penta_model(X, 0.3, f);
      const SolidPenta15 e = element(m);
      const auto Bg = e.integration_point_strain_operators();
      ASSERT_EQ(Bg.size(), 21u);
      for (const auto &A : constant_strain_fields()) {
        const auto u = linear_field(X, A);
        const auto eps = voigt(A);
        for (const auto &B : Bg)
          EXPECT_LT((B * u - eps).cwiseAbs().maxCoeff(), 1e-9 * eps.cwiseAbs().maxCoeff());
        for (const auto &p : e.recover(std::span<const double>(u.data(), 45), {}, 0.0))
          EXPECT_LT((p.strain - eps).cwiseAbs().maxCoeff(), 1e-9 * eps.cwiseAbs().maxCoeff());
      }
    }
}

TEST(SolidPenta15, DoesNoExtraWorkAgainstConstantStress) {
  // The other half of the mesh patch test: K u for a linear u (the nodal
  // forces of its constant stress) equals that of the compatible element.
  // Without the zero-mean correction the covariant-frame projection would
  // reproduce constant strain but miss this on curved elements.
  for (const Shape &X : {curved_distorted(), shell_segment()}) {
    const Mat45 K = element(penta_model(X)).stiffness_matrix();
    const Mat45 Kf = element(penta_model(X, 0.3, SolidFormulation::Full)).stiffness_matrix();
    for (const auto &A : constant_strain_fields()) {
      const auto u = linear_field(X, A);
      const Vec45 fK = K * u, fF = Kf * u;
      EXPECT_LT((fK - fF).cwiseAbs().maxCoeff(), 1e-11 * fF.cwiseAbs().maxCoeff());
    }
  }
}

TEST(SolidPenta15, StiffnessIsInvariantToRotationAndRenumbering) {
  // K(R X) = Q K(X) Q^T; and all twelve numberings of the wedge (triangle
  // rotations, swapping the triangles, and the mirrored, negatively oriented
  // ones) give the same stiffness once mapped back.  The covariant frame
  // makes this exact: triangle rotations mix g_1 and g_2 by a constant map.
  const Shape X = curved_distorted();
  for (SolidFormulation f : {SolidFormulation::EAS, SolidFormulation::Full}) {
    const Model m = penta_model(X, 0.3, f);
    const Mat45 K0 = element(m).stiffness_matrix();
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -0.5, 0.8).normalized()).toRotationMatrix();
    Shape Xr = X;
    std::transform(X.begin(), X.end(), Xr.begin(),
                   [&](const Eigen::Vector3d &x) -> Eigen::Vector3d { return R * x; });
    const Mat45 Kr = element(penta_model(Xr, 0.3, f)).stiffness_matrix();
    Mat45 Q = Mat45::Zero();
    for (int a = 0; a < 15; ++a)
      Q.block<3, 3>(3 * a, 3 * a) = R;
    EXPECT_LT((Kr - Q * K0 * Q.transpose()).cwiseAbs().maxCoeff(),
              1e-12 * K0.cwiseAbs().maxCoeff());

    const auto numberings = all_numberings();
    ASSERT_EQ(numberings.size(), 12u);
    for (const auto &p : numberings) {
      const Order order = renumbered(p);
      const Mat45 K = element(m, order).stiffness_matrix();
      Mat45 P = Mat45::Zero();
      for (int i = 0; i < 15; ++i)
        P.block<3, 3>(3 * (order[static_cast<std::size_t>(i)] - 1), 3 * i).setIdentity();
      EXPECT_LT((P * K * P.transpose() - K0).cwiseAbs().maxCoeff(),
                1e-12 * K0.cwiseAbs().maxCoeff())
          << p[0] << p[1] << p[2] << p[3] << p[4] << p[5];
    }
  }
}

TEST(SolidPenta15, FreeThermalExpansionIsStressFree) {
  // Uniform temperature on the curved distorted element: the thermal load is
  // K times the free expansion u = alpha dT x, and recovery of that
  // displacement gives zero stress at the centre and corners.
  const double alpha = 1e-5, dT = 100.0;
  const Shape X = curved_distorted();
  const Model m = penta_model(X, 0.3, SolidFormulation::EAS, alpha);
  const SolidPenta15 e = element(m);
  const std::vector<double> T(15, dT);
  const Eigen::VectorXd f = e.thermal_load(T, 0.0);
  const auto u = linear_field(X, alpha * dT * Eigen::Matrix3d::Identity());
  const Eigen::VectorXd Ku = e.stiffness_matrix() * u;
  EXPECT_LT((Ku - f).cwiseAbs().maxCoeff(), 1e-10 * f.cwiseAbs().maxCoeff());
  for (const auto &p : e.recover(std::span<const double>(u.data(), 45), T, 0.0)) {
    EXPECT_LT(p.stress.cwiseAbs().maxCoeff(), 1e-9 * 1e6 * alpha * dT);
    EXPECT_NEAR(p.strain(0), alpha * dT, 1e-12);
  }
}

TEST(SolidPenta15, ConsistentMassCarriesTheElementMassAndLumpsPositive) {
  // One direction's mass terms sum to rho V.  The base is a sheared
  // triangle of area 3 (det [[2, 0], [0.3, 3]] / 2) and the height varies
  // linearly, 1.5 (1 + 0.6 L1), whose mean over the triangle is 1.5 * 1.2, so
  // V = 3 * 1.8 = 5.4.  The HRZ lumped mass is positive at every grid;
  // row-sum lumping gives negative corner masses for this element.
  const Shape X = mapped([](double L1, double L2, double z) {
    const double h = 0.75 * (1.0 + 0.6 * L1);
    return Eigen::Vector3d(2.0 * L1 + 0.3 * L2, 3.0 * L2, h * (z + 1.0));
  });
  const Model m = penta_model(X);
  const SolidPenta15 e = element(m);
  const auto M = e.mass_matrix();
  double total = 0.0;
  for (int a = 0; a < 15; ++a)
    for (int b = 0; b < 15; ++b)
      total += M(3 * a, 3 * b);
  EXPECT_NEAR(total, 3.0 * 5.4, 1e-10);
  EXPECT_LT((M - M.transpose()).cwiseAbs().maxCoeff(), 1e-14);
  double rowsum_corner = 0.0;
  for (int b = 0; b < 15; ++b)
    rowsum_corner += M(0, 3 * b);
  EXPECT_LT(rowsum_corner, 0.0); // why HRZ, not row sums
  const auto L = e.lumped_mass_matrix();
  EXPECT_GT(L.diagonal().minCoeff(), 0.0);
  EXPECT_NEAR(L.diagonal().sum(), 3.0 * 3.0 * 5.4, 1e-10);
}

TEST(SolidPenta15, OmittedMidsideGridsGiveTheElementWithLinearEdges) {
  // Omitting a midside grid makes its edge linear.  The element must then
  // equal the complete element with that grid at the edge midpoint and
  // constrained to u_m = (u_a + u_b) / 2: K' = T' K T, M' = T' M T and
  // f' = T' f, where T maps the omitted element's DOFs (zero at the omitted
  // grids) to the complete element's.  The assumed strain keeps this, since
  // Bbar is linear in B column by column and the geometry is unchanged.  The
  // omitted grids are on a bottom, a vertical and a top edge of a curved,
  // distorted shape.
  const std::array<std::size_t, 3> omitted{7, 11, 12}; // G8, G12, G13
  Shape X = curved_distorted();
  for (std::size_t mid : omitted) {
    const auto &e = kPenta15Edges[mid - 6];
    X[mid] = 0.5 * (X[static_cast<std::size_t>(e[0])] + X[static_cast<std::size_t>(e[1])]);
  }
  Order order = identity_order();
  for (std::size_t mid : omitted)
    order[mid] = 0;
  Mat45 T = Mat45::Identity();
  for (std::size_t mid : omitted) {
    const auto &e = kPenta15Edges[mid - 6];
    for (int d = 0; d < 3; ++d) {
      const auto r = static_cast<Eigen::Index>(3 * mid) + d;
      T(r, r) = 0.0;
      T(r, 3 * e[0] + d) = 0.5;
      T(r, 3 * e[1] + d) = 0.5;
    }
  }
  const double alpha = 1e-5;
  std::vector<double> temps(15);
  for (std::size_t a = 0; a < 15; ++a)
    temps[a] = 100.0 + 30.0 * X[a](0) - 20.0 * X[a](2);
  for (std::size_t mid : omitted) {
    const auto &e = kPenta15Edges[mid - 6];
    temps[mid] =
        0.5 * (temps[static_cast<std::size_t>(e[0])] + temps[static_cast<std::size_t>(e[1])]);
  }
  for (SolidFormulation f : {SolidFormulation::EAS, SolidFormulation::Full}) {
    const Model m = penta_model(X, 0.3, f, alpha);
    const SolidPenta15 full = element(m);
    const SolidPenta15 part = element(m, order);
    const Mat45 K = full.stiffness_matrix();
    const Mat45 Kp = part.stiffness_matrix();
    EXPECT_LT((Kp - T.transpose() * K * T).cwiseAbs().maxCoeff(), 1e-12 * K.cwiseAbs().maxCoeff());
    const Mat45 M = full.mass_matrix();
    EXPECT_LT((part.mass_matrix() - T.transpose() * M * T).cwiseAbs().maxCoeff(),
              1e-13 * M.cwiseAbs().maxCoeff());
    const Eigen::VectorXd fth = full.thermal_load(temps, 0.0);
    EXPECT_LT((part.thermal_load(temps, 0.0) - T.transpose() * fth).cwiseAbs().maxCoeff(),
              1e-12 * fth.cwiseAbs().maxCoeff());
    // Recovery of a constrained displacement agrees too.
    Vec45 u = Vec45::Zero();
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> uni(-1e-3, 1e-3);
    for (int i = 0; i < 45; ++i)
      u(i) = uni(rng);
    for (std::size_t mid : omitted)
      u.segment<3>(static_cast<Eigen::Index>(3 * mid)).setZero();
    const Vec45 uc = T * u;
    const auto rp = part.recover(std::span<const double>(u.data(), 45), temps, 0.0);
    const auto rc = full.recover(std::span<const double>(uc.data(), 45), temps, 0.0);
    for (std::size_t k = 0; k < rp.size(); ++k)
      EXPECT_LT((rp[k].stress - rc[k].stress).cwiseAbs().maxCoeff(),
                1e-9 * rc[k].stress.cwiseAbs().maxCoeff());

    // On the 36 active DOFs: exactly the six rigid modes.
    std::vector<Eigen::Index> active;
    for (Eigen::Index i = 0; i < 45; ++i)
      if (std::find(omitted.begin(), omitted.end(), static_cast<std::size_t>(i / 3)) ==
          omitted.end())
        active.push_back(i);
    Eigen::MatrixXd Ka(active.size(), active.size());
    for (std::size_t i = 0; i < active.size(); ++i)
      for (std::size_t j = 0; j < active.size(); ++j)
        Ka(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = Kp(active[i], active[j]);
    const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Ka).eigenvalues();
    EXPECT_LT(std::abs(ev(5)), 1e-10 * ev.maxCoeff());
    EXPECT_GT(ev(6), 1e-6 * ev.maxCoeff());
  }
}

TEST(SolidPenta15, QuarterPointCornerIsRecoveredByExtrapolation) {
  // With the G1-G2 and G1-G3 midside grids at the quarter points next to G1
  // (a crack-tip element), the Jacobian vanishes at G1 while staying
  // positive at the integration points.  Recovery at G1 must then
  // extrapolate from the 3x2 Gauss points; for a linear displacement that
  // still gives the exact strain, and the stress stays finite.
  Shape X = parent();
  X[6] = 0.75 * X[0] + 0.25 * X[1]; // G7 on G1-G2
  X[8] = 0.75 * X[0] + 0.25 * X[2]; // G9 on G3-G1
  X[12] = 0.75 * X[3] + 0.25 * X[4]; // G13 on G4-G5
  X[14] = 0.75 * X[3] + 0.25 * X[5]; // G15 on G6-G4
  const Model m = penta_model(X);
  const SolidPenta15 e = element(m);
  Eigen::Matrix3d A;
  A << 1.0, 0.4, -0.2, 0.3, -0.5, 0.6, 0.1, 0.2, 0.7;
  A *= 1e-3;
  const auto u = linear_field(X, A);
  const auto eps = voigt(A);
  const auto pts = e.recover(std::span<const double>(u.data(), 45), {}, 0.0);
  for (std::size_t k = 0; k < pts.size(); ++k) {
    EXPECT_TRUE(pts[k].stress.allFinite()) << k;
    EXPECT_LT((pts[k].strain - eps).cwiseAbs().maxCoeff(), 1e-12) << k;
  }
}

TEST(SolidPenta15, FoldedElementsAreRejected) {
  // A midside grid pushed past the opposite corner folds the element: the
  // Jacobian changes sign inside it.
  Shape X = parent();
  X[9] = Eigen::Vector3d(1.0, 0.0, 1.6); // G10 beyond G4 on the G1-G4 edge
  EXPECT_THROW((void)element(penta_model(X)).stiffness_matrix(), SolverError);
}
