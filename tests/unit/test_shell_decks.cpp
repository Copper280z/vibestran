// tests/unit/test_shell_decks.cpp
// Shell behaviour set up through bulk data: ZOFFS on a curved panel, the
// thermal resultants of a PSHELL with membrane-bending coupling (MID4) and
// of TEMPP1 element temperatures on free plates (closed form), MCID 0 as the
// basic system, and load cards that cannot be applied being reported as
// fatal.

#include <gtest/gtest.h>
#include "io/bdf_parser.hpp"
#include "solver/linear_static.hpp"
#include "solver/solver_backend.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <sstream>
#include <string>

using namespace vibestran;

namespace {

enum class Mesh { Quad, Tria };

/// A free square plate, L = 4 in the xy plane, n x n cells (CQUAD4, or each
/// cell split into two CTRIA3 whose G1-G2 sides run along +-x, so every
/// element's output frame has x parallel to basic x), held 3-2-1 at three
/// corners.  `extra` holds the property, materials and temperatures; the
/// elements use PID 1 and IDs 1, 2, ...
std::string free_plate(Mesh mesh, int n, const std::string &extra,
                       const std::string &case_control = "TEMP(LOAD) = 12\n") {
  constexpr double L = 4.0;
  std::ostringstream os;
  os << "SOL 101\nCEND\nSPC = 1\n" << case_control
     << "DISPLACEMENT = ALL\nSTRESS = ALL\nSTRAIN = ALL\nFORCE = ALL\nBEGIN BULK\n"
     << extra;
  const auto id = [n](int i, int j) { return 1 + i + (n + 1) * j; };
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i)
      os << std::format("GRID,{},,{:#},{:#},0.\n", id(i, j), L * i / n, L * j / n);
  int e = 1;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      if (mesh == Mesh::Quad) {
        os << std::format("CQUAD4,{},1,{},{},{},{}\n", e++, id(i, j), id(i + 1, j),
                          id(i + 1, j + 1), id(i, j + 1));
      } else {
        os << std::format("CTRIA3,{},1,{},{},{}\n", e++, id(i, j), id(i + 1, j),
                          id(i + 1, j + 1));
        os << std::format("CTRIA3,{},1,{},{},{}\n", e++, id(i + 1, j + 1), id(i, j + 1),
                          id(i, j));
      }
    }
  os << std::format("SPC1,1,123,{}\nSPC1,1,23,{}\nSPC1,1,3,{}\nENDDATA\n", id(0, 0),
                    id(n, 0), id(0, n));
  return os.str();
}

SolverResults solve(const std::string &deck) {
  Model model = BdfParser::parse_string(deck);
  LinearStaticSolver solver(std::make_unique<LdltSolverBackend>());
  return solver.solve(model);
}

double grid_w(const SubCaseResults &r, int grid) {
  const auto it = std::ranges::find_if(r.displacements,
                                       [&](const NodeDisplacement &d) { return d.node.value == grid; });
  return it != r.displacements.end() ? it->d[2] : std::nan("");
}

/// Every element's centroid strain, curvature and resultants against the
/// uniform free state (eps0, kappa) with zero resultants, and the plate's
/// centre deflection against the closed form under the 3-2-1 supports,
/// w(L/2, L/2) = (kxy - kx - ky) L^2 / 8.
void expect_free_state(const SubCaseResults &r, int n, const Eigen::Vector3d &eps0,
                       const Eigen::Vector3d &kappa, double n_scale, double m_scale) {
  ASSERT_FALSE(r.plate_stresses.empty());
  const double es = std::max(eps0.norm(), 1e-6 * kappa.norm()),
               ks = std::max(kappa.norm(), 1e-6 * eps0.norm());
  for (const PlateStress &ps : r.plate_stresses) {
    const ShellStrain &s = ps.strain;
    EXPECT_NEAR(s.ex, eps0(0), 1e-6 * es) << "element " << ps.eid.value;
    EXPECT_NEAR(s.ey, eps0(1), 1e-6 * es) << "element " << ps.eid.value;
    EXPECT_NEAR(s.exy, eps0(2), 1e-6 * es) << "element " << ps.eid.value;
    EXPECT_NEAR(s.kx, kappa(0), 1e-6 * ks) << "element " << ps.eid.value;
    EXPECT_NEAR(s.ky, kappa(1), 1e-6 * ks) << "element " << ps.eid.value;
    EXPECT_NEAR(s.kxy, kappa(2), 1e-6 * ks) << "element " << ps.eid.value;
    for (const double v : {ps.nx, ps.ny, ps.nxy})
      EXPECT_NEAR(v, 0.0, 1e-6 * n_scale) << "element " << ps.eid.value;
    for (const double v : {ps.mx, ps.my, ps.mxy})
      EXPECT_NEAR(v, 0.0, 1e-6 * m_scale) << "element " << ps.eid.value;
  }
  constexpr double L = 4.0;
  const int centre = 1 + n / 2 + (n + 1) * (n / 2);
  EXPECT_NEAR(grid_w(r, centre), (kappa(2) - kappa(0) - kappa(1)) * L * L / 8.0,
              1e-6 * kappa.norm() * L * L);
}

// MID1 = MID2 = MID3 = MAT1 (E 1e7, nu 0.3, alpha 1e-5, TREF 20); MID4 = an
// orthotropic MAT2 with A1/A2 = 1e-5/2e-5, as in MSC's coupled-thermal decks.
const std::string kMid4Section =
    "PSHELL,1,1,0.1,1,,1\n,,,2\n"
    "MAT1,1,1.0E7,,0.3,0.1,1.0E-5,20.\n"
    "MAT2,2,100000.,20000.,0.,50000.,0.,20000.,0.\n,1.0E-5,2.0E-5,0.,20.\n";

/// [A B; B D] of kMid4Section, by hand: A = t Q1, B = t^2 G4, D = t^3/12 Q1.
Eigen::Matrix<double, 6, 6> mid4_stiffness() {
  constexpr double t = 0.1, E = 1.0e7, nu = 0.3;
  Eigen::Matrix3d Q1, G4;
  Q1 << 1.0, nu, 0.0, nu, 1.0, 0.0, 0.0, 0.0, 0.5 * (1.0 - nu);
  Q1 *= E / (1.0 - nu * nu);
  G4 << 1.0e5, 2.0e4, 0.0, 2.0e4, 5.0e4, 0.0, 0.0, 0.0, 2.0e4;
  Eigen::Matrix<double, 6, 6> C;
  C << t * Q1, t * t * G4, t * t * G4, (t * t * t / 12.0) * Q1;
  return C;
}

Eigen::Vector3d mid4_G4_a4() {
  Eigen::Matrix3d G4;
  G4 << 1.0e5, 2.0e4, 0.0, 2.0e4, 5.0e4, 0.0, 0.0, 0.0, 2.0e4;
  return G4 * Eigen::Vector3d(1.0e-5, 2.0e-5, 0.0);
}

} // namespace

TEST(ShellThermal, Mid4UniformTemperatureCurlsAFreePlateAsMscNastranDoes) {
  // A uniform rise dT acts on {N_T; M_T} = {t Q1 a1; t^2 G4 a4} dT: each
  // stiffness with its own material's expansion.  The free plate takes the
  // uniform state [A B; B D]^-1 {N_T; M_T} dT with no stress resultant.
  // MSC Nastran 2025.2 (CQUAD8, the same section, dT = 100) gives
  // eps0 = (9.9992e-4, 9.9977e-4, 0), kappa = (6.011e-5, 5.281e-4, 0).
  constexpr double t = 0.1, E = 1.0e7, nu = 0.3, a1 = 1.0e-5, dT = 100.0;
  Eigen::Matrix<double, 6, 1> load;
  load << Eigen::Vector3d(1.0, 1.0, 0.0) * (t * E / (1.0 - nu) * a1), t * t * mid4_G4_a4();
  const Eigen::Matrix<double, 6, 1> free = mid4_stiffness().ldlt().solve(load * dT);
  EXPECT_NEAR(free(0), 9.9992e-4, 1e-8);
  EXPECT_NEAR(free(1), 9.9977e-4, 1e-8);
  EXPECT_NEAR(free(3), 6.011e-5, 1e-8);
  EXPECT_NEAR(free(4), 5.281e-4, 1e-7);
  for (const Mesh mesh : {Mesh::Quad, Mesh::Tria}) {
    SCOPED_TRACE(mesh == Mesh::Quad ? "CQUAD4" : "CTRIA3");
    const SolverResults res = solve(free_plate(mesh, 4, kMid4Section + "TEMPD,12,120.\n"));
    expect_free_state(res.subcases.at(0), 4, free.head<3>(), free.tail<3>(),
                      load.head<3>().norm() * dT, load.tail<3>().norm() * dT);
  }
}

TEST(ShellThermal, Tempp1GradientBendsAFreeIsotropicPlateWithoutStress) {
  // T(z) = TBAR + T' z with TBAR = TREF: the free plate bends to the
  // curvature alpha T' (Nastran kappa = -alpha T', hot side +z convex) with
  // no membrane strain and no resultants.  The TEMPD of the same set (50
  // degrees above TREF) is overridden by every element's TEMPP1, given by a
  // THRU range on the continuation.
  constexpr double alpha = 1.0e-5, tprime = 50.0, t = 0.1, E = 1.0e7, nu = 0.3;
  const std::string extra = "PSHELL,1,1,0.1,1,,1\nMAT1,1,1.0E7,,0.3,0.1,1.0E-5,20.\n"
                            "TEMPD,12,70.\nTEMPP1,12,1,20.,50.\n,2,THRU,32\n";
  const SolverResults res = solve(free_plate(Mesh::Tria, 4, extra));
  const double m_scale = E * t * t * t / (12.0 * (1.0 - nu)) * alpha * tprime;
  expect_free_state(res.subcases.at(0), 4, Eigen::Vector3d::Zero(),
                    Eigen::Vector3d(-alpha * tprime, -alpha * tprime, 0.0),
                    m_scale / t, m_scale);
  EXPECT_TRUE(res.summary.fatals.empty());
}

TEST(ShellThermal, Tempp1GradientWithMid4CouplingMatchesTheClosedForm) {
  // With MID4 the gradient also loads the membrane: {N_T'; M_T'} =
  // {-t^2 G4 a4; -I Q2 a2} per unit T' (MSC Nastran gives
  // eps0 = (-2.504e-8, -2.200e-7, 0), kappa = (-4.99959e-4, -4.99887e-4, 0)
  // for T' = 50).  TBAR = TREF leaves no uniform part.
  constexpr double t = 0.1, E = 1.0e7, nu = 0.3, a2 = 1.0e-5, tprime = 50.0;
  Eigen::Matrix<double, 6, 1> load;
  load << -t * t * mid4_G4_a4(),
      -Eigen::Vector3d(1.0, 1.0, 0.0) * (E * t * t * t / (12.0 * (1.0 - nu)) * a2);
  const Eigen::Matrix<double, 6, 1> free = mid4_stiffness().ldlt().solve(load * tprime);
  EXPECT_NEAR(free(0), -2.504e-8, 1e-11);
  EXPECT_NEAR(free(1), -2.200e-7, 1e-10);
  EXPECT_NEAR(free(3), -4.99959e-4, 1e-9);
  EXPECT_NEAR(free(4), -4.99887e-4, 1e-9);
  const SolverResults res =
      solve(free_plate(Mesh::Tria, 4, kMid4Section + "TEMPP1,12,1,20.,50.\n,2,THRU,32\n"));
  expect_free_state(res.subcases.at(0), 4, free.head<3>(), free.tail<3>(),
                    load.head<3>().norm() * tprime, load.tail<3>().norm() * tprime);
}

TEST(ShellThermal, Tempp1MeanTemperatureReplacesTheGridTemperatures) {
  // TBAR 30 above TREF on every element, with grid temperatures (TEMP) of
  // the same set that would expand the plate by a different amount: the
  // free plate expands uniformly by alpha (TBAR - TREF).
  constexpr double alpha = 1.0e-5;
  std::string extra = "PSHELL,1,1,0.1,1,,1\nMAT1,1,1.0E7,,0.3,0.1,1.0E-5,20.\n"
                      "TEMPP1,12,1,50.,0.\n,2,THRU,16\nTEMPD,12,500.\nTEMP,12,1,900.\n";
  const SolverResults res = solve(free_plate(Mesh::Quad, 4, extra));
  const double n_scale = 0.1 * 1.0e7 / 0.7 * 30.0 * alpha;
  expect_free_state(res.subcases.at(0), 4, Eigen::Vector3d(30.0 * alpha, 30.0 * alpha, 0.0),
                    Eigen::Vector3d::Zero(), n_scale, n_scale * 0.1);
}

TEST(ShellThermal, ACquad4Tempp1GradientIsNotSilentlyDropped) {
  // The CQUAD4 does not yet take a through-thickness gradient: the subcase
  // must say so in a fatal message rather than pass for a loaded one.
  const std::string extra = "PSHELL,1,1,0.1,1,,1\nMAT1,1,1.0E7,,0.3,0.1,1.0E-5,20.\n"
                            "TEMPP1,12,1,20.,50.\n,2,THRU,16\n";
  const SolverResults res = solve(free_plate(Mesh::Quad, 4, extra));
  ASSERT_EQ(res.summary.fatals.size(), 1u);
  EXPECT_NE(res.summary.fatals[0].find("TPRIME"), std::string::npos) << res.summary.fatals[0];
  // TBAR = TREF, so nothing else loads the plate.
  for (const PlateStress &ps : res.subcases.at(0).plate_stresses)
    EXPECT_NEAR(ps.strain.kx, 0.0, 1e-12);
}

TEST(ShellLoads, AnUnsupportedLoadCardInTheSelectedSetIsFatal) {
  // RFORCE1 is read but not applied: a subcase that selects it, directly or
  // through a LOAD combination, is told it ran without it; one that does
  // not, is not.  DEFORM 7 shares the FORCE set's ID, but DEFORM sets are
  // selected by the DEFORM command, so LOAD = 7 has not selected it.
  const std::string extra = "PSHELL,1,1,0.1,1,,1\nMAT1,1,1.0E7,,0.3,0.1,1.0E-5,20.\n"
                            "FORCE,7,25,,1.,0.,0.,1.\nRFORCE1,8,1,,10.,0.,0.,1.\n"
                            "DEFORM,7,1,0.001\nLOAD,9,1.,1.,7,1.,8\n";
  const auto run = [&](const char *load) {
    return solve(free_plate(Mesh::Quad, 4, extra, std::format("LOAD = {}\n", load)));
  };
  for (const char *selected : {"8", "9"}) {
    const SolverResults res = run(selected);
    ASSERT_EQ(res.summary.fatals.size(), 1u) << "LOAD = " << selected;
    EXPECT_NE(res.summary.fatals[0].find("RFORCE1 8"), std::string::npos) << res.summary.fatals[0];
    EXPECT_NE(res.summary.fatals[0].find("WITHOUT"), std::string::npos) << res.summary.fatals[0];
  }
  EXPECT_TRUE(run("7").summary.fatals.empty());
}

TEST(ShellMaterialAxes, McidZeroIsTheBasicSystem) {
  // An orthotropic (MAT8) plate on a mesh turned 30 degrees in its plane, so
  // that no G1-G2 side is along basic x: MCID 0 must give exactly what a
  // CORD2R identical to basic gives, and differ from THETA = 0.
  for (const Mesh mesh : {Mesh::Quad, Mesh::Tria}) {
    SCOPED_TRACE(mesh == Mesh::Quad ? "CQUAD4" : "CTRIA3");
    const auto deck = [mesh](const std::string &field) {
      std::ostringstream os;
      os << "SOL 101\nCEND\nSPC = 1\nLOAD = 1\nDISPLACEMENT = ALL\nBEGIN BULK\n"
            "PSHELL,1,8,0.1,8,,8\nMAT8,8,2.0E7,1.0E6,0.3,6.0E5,5.0E5,4.0E5\n"
            "CORD2R,7,,0.,0.,0.,0.,0.,1.\n,1.,0.,0.\n";
      const double c = std::cos(std::numbers::pi / 6.0), s = std::sin(std::numbers::pi / 6.0);
      const auto id = [](int i, int j) { return 1 + i + 3 * j; };
      for (int j = 0; j <= 2; ++j)
        for (int i = 0; i <= 2; ++i)
          os << std::format("GRID,{},,{:#},{:#},0.\n", id(i, j), c * i - s * j, s * i + c * j);
      int e = 1;
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
          if (mesh == Mesh::Quad) {
            os << std::format("CQUAD4,{},1,{},{},{},{},{}\n", e++, id(i, j), id(i + 1, j),
                              id(i + 1, j + 1), id(i, j + 1), field);
          } else {
            os << std::format("CTRIA3,{},1,{},{},{},{}\n", e++, id(i, j), id(i + 1, j),
                              id(i + 1, j + 1), field);
            os << std::format("CTRIA3,{},1,{},{},{},{}\n", e++, id(i, j), id(i + 1, j + 1),
                              id(i, j + 1), field);
          }
        }
      os << "SPC1,1,123456,1,4,7\nFORCE,1,3,,1.,1.,0.5,0.\nFORCE,1,9,,1.,0.,1.,0.1\n"
            "ENDDATA\n";
      return os.str();
    };
    const auto disp = [&](const std::string &field) {
      const SolverResults res = solve(deck(field));
      std::vector<double> u;
      for (const NodeDisplacement &nd : res.subcases.at(0).displacements)
        u.insert(u.end(), nd.d.begin(), nd.d.end());
      return Eigen::Map<const Eigen::VectorXd>(u.data(), static_cast<Eigen::Index>(u.size()))
          .eval();
    };
    const Eigen::VectorXd basic = disp("0"), cord = disp("7"), theta0 = disp("0.");
    ASSERT_GT(basic.norm(), 0.0);
    EXPECT_LT((basic - cord).norm(), 1e-12 * basic.norm());
    EXPECT_GT((basic - theta0).norm(), 1e-2 * basic.norm());
  }
}

TEST(ShellOffsets, OffsetCylindricalPanelConvergesLikeTheUnoffsetOne) {
  // Cantilevered cylindrical panel (R = 5, t = 0.1, 0.8 rad, length 4)
  // loaded radially at the free edge, n x n cells: CQUAD4, CTRIA3, or both
  // (alternate rows, sharing grids).  ZOFFS = t/2 moves the shell 0.05
  // outwards, which changes the answer by about 2 % (MSC: 0.987 under
  // pressure), not by a mesh-dependent factor.  With each element offset
  // along its own normal, the rotation about a grid's tilted, shared
  // director, held only by the weak drill penalty, fed the reference-surface
  // translations and relieved the membrane: the CTRIA3 panel came out 1.5x,
  // 2.8x and 4.8x too soft at n = 4, 8 and 16.
  constexpr double R = 5.0, L = 4.0, phi = 0.8;
  enum class Cells { Quad, Tria, Mixed };
  const auto tip_radial = [&](Cells cells, int n, double zoffs) {
    std::ostringstream os;
    os << "SOL 101\nCEND\nSPC = 1\nLOAD = 1\nDISPLACEMENT = ALL\nBEGIN BULK\n"
          "MAT1,1,1.0E7,,0.3\nPSHELL,1,1,0.1,1,,1\n";
    const auto id = [n](int i, int j) { return 1 + i + (n + 1) * j; };
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) {
        const double a = phi * (static_cast<double>(j) / n - 0.5);
        os << std::format("GRID,{},,{:#},{:#},{:#}\n", id(i, j), L * i / n, R * std::sin(a),
                          R * std::cos(a));
      }
    int e = 1;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        if (cells == Cells::Quad || (cells == Cells::Mixed && j % 2 == 0)) {
          os << std::format("CQUAD4,{},1,{},{},{},{},,{:#}\n", e++, id(i, j), id(i + 1, j),
                            id(i + 1, j + 1), id(i, j + 1), zoffs);
        } else {
          os << std::format("CTRIA3,{},1,{},{},{},,{:#}\n", e++, id(i, j), id(i + 1, j),
                            id(i + 1, j + 1), zoffs);
          os << std::format("CTRIA3,{},1,{},{},{},,{:#}\n", e++, id(i, j), id(i + 1, j + 1),
                            id(i, j + 1), zoffs);
        }
      }
    for (int j = 0; j <= n; ++j) {
      const double a = phi * (static_cast<double>(j) / n - 0.5);
      os << std::format("SPC1,1,123456,{}\n", id(0, j));
      os << std::format("FORCE,1,{},,{:#},0.,{:#},{:#}\n", id(n, j), 0.1 / (n + 1),
                        std::sin(a), std::cos(a));
    }
    os << "ENDDATA\n";
    const SolverResults res = solve(os.str());
    return grid_w(res.subcases.at(0), id(n, n / 2));
  };
  // The ratio settles near 0.975 for every mesh (0.981, 0.977, 0.974).
  for (const Cells cells : {Cells::Quad, Cells::Tria, Cells::Mixed})
    for (int n : {4, 8, 16})
      EXPECT_NEAR(tip_radial(cells, n, 0.05) / tip_radial(cells, n, 0.0), 0.975, 0.01)
          << "cells " << static_cast<int>(cells) << ", n = " << n;
}

TEST(ShellLoads, RforceSpinsAThinRingToItsClosedFormHoopStrain) {
  // A free thin ring (R = 10, 72 facets, a band 1 long) spinning about its
  // axis: hoop stress rho w^2 R^2, so the radial growth is rho w^2 R^3 / E.
  // The axis passes through grid G = (0, 0, 0.5) along R = (0, 0, 2), A = 0.5,
  // so w = 2 pi A |R| = 2 pi; the LOAD combination (2 x 0.5) scales the force.
  constexpr int kN = 72;
  constexpr double R = 10.0, rho = 0.1, E = 1.0e7;
  for (const Mesh mesh : {Mesh::Quad, Mesh::Tria}) {
    SCOPED_TRACE(mesh == Mesh::Quad ? "CQUAD4" : "CTRIA3");
    std::ostringstream os;
    os << "SOL 101\nCEND\nSPC = 1\nLOAD = 3\nDISPLACEMENT = ALL\nBEGIN BULK\n"
          "PSHELL,1,1,0.1,1,,1\nMAT1,1,1.0E7,,0.3,0.1\n"
          "GRID,999,,0.,0.,0.5\nRFORCE,2,999,,0.5,0.,0.,2.\nLOAD,3,2.,0.5,2\n";
    const auto id = [](int i, int j) { return 1 + (i % kN) + kN * j; };
    for (int j = 0; j <= 2; ++j)
      for (int i = 0; i < kN; ++i) {
        const double a = 2.0 * std::numbers::pi * i / kN;
        os << std::format("GRID,{},,{:#},{:#},{:#}\n", id(i, j), R * std::cos(a),
                          R * std::sin(a), 0.5 * j);
      }
    int e = 1;
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < kN; ++i) {
        if (mesh == Mesh::Quad) {
          os << std::format("CQUAD4,{},1,{},{},{},{}\n", e++, id(i, j), id(i + 1, j),
                            id(i + 1, j + 1), id(i, j + 1));
        } else {
          os << std::format("CTRIA3,{},1,{},{},{}\n", e++, id(i, j), id(i + 1, j),
                            id(i + 1, j + 1));
          os << std::format("CTRIA3,{},1,{},{},{}\n", e++, id(i, j), id(i + 1, j + 1),
                            id(i, j + 1));
        }
      }
    // Rigid motions only: the bottom edge's axial motion, and in-plane
    // translation and spin through grids at 0, 90 and 180 degrees.
    os << std::format("SPC1,1,123456,999\nSPC1,1,3,{},THRU,{}\n", id(0, 0), id(kN - 1, 0));
    os << std::format("SPC1,1,2,{},{}\nSPC1,1,1,{}\nENDDATA\n", id(0, 0), id(kN / 2, 0),
                      id(kN / 4, 0));
    const SolverResults res = solve(os.str());
    const double w = 2.0 * std::numbers::pi;
    const double expected = rho * w * w * R * R * R / E;
    for (const NodeDisplacement &nd : res.subcases.at(0).displacements) {
      if (nd.node.value == 999)
        continue;
      EXPECT_NEAR(std::hypot(nd.d[0], nd.d[1]), expected, 5e-3 * expected)
          << "grid " << nd.node.value;
    }
  }
}
