// tests/integration/test_penta15_reference.cpp
// The projected assumed-strain CPENTA15 (solid_penta15.hpp,
// CPENTA15_FORMULATION.md) through the whole solver, on the decks of
// tests/integration/data/penta15_reference (README.md there says where each
// comes from).
//
// * Thin-shell benchmarks, one element through the thickness: the CHEXA20
//   decks with every hexahedron split into two wedges, against the numpy
//   prototype of the formulation (tools/research/penta15_prototype) and the
//   shell-theory references; and the standard displacement element (ISOP =
//   FULL) for contrast.
// * Exact solutions: a curved, distorted patch (both formulations, and with
//   omitted midside grids), PLOAD4 on triangular and quadrilateral faces,
//   the Lame cylinder near incompressibility, a linear temperature field,
//   and a rod under gravity.
// * MSC Nastran: its CPENTA15 (ISOP = FULL) results for a curved
//   constant-stress deck from the validation suite.
// * Frequencies of a rod, with consistent and lumped mass.

#include <gtest/gtest.h>
#include "io/bdf_parser.hpp"
#include "io/results.hpp"
#include "solver/eigensolver_backend.hpp"
#include "solver/linear_static.hpp"
#include "solver/modal.hpp"
#include "solver/solver_backend.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <numeric>
#include <iterator>
#include <cmath>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace vibestran;

namespace {

std::filesystem::path deck_path(const std::string &deck) {
  const std::filesystem::path p = std::filesystem::path(__FILE__).parent_path() / "data" /
                                  "penta15_reference" / (deck + ".bdf");
  if (!std::filesystem::exists(p))
    throw std::runtime_error("penta15 reference deck not found: " + p.string());
  return p;
}

struct StaticRun {
  Model model;
  SolverResults results;
  std::map<int, std::array<double, 6>> disp;
};

StaticRun solve(Model model) {
  StaticRun run{std::move(model), {}, {}};
  LinearStaticSolver solver(std::make_unique<EigenSolverBackend>());
  run.results = solver.solve(run.model);
  for (const auto &nd : run.results.subcases.at(0).displacements)
    run.disp[nd.node.value] = nd.d;
  return run;
}

/// The deck solved with its own PSOLIDs, or with every PSOLID set to `isop`.
const StaticRun &static_run(const std::string &deck,
                            std::optional<SolidFormulation> isop = std::nullopt) {
  static std::map<std::pair<std::string, int>, StaticRun> cache;
  const auto key = std::pair{deck, isop ? static_cast<int>(*isop) : -1};
  if (const auto it = cache.find(key); it != cache.end())
    return it->second;
  Model model = BdfParser::parse_file(deck_path(deck));
  if (isop)
    for (auto &[pid, prop] : model.properties)
      if (auto *ps = std::get_if<PSolid>(&prop))
        ps->isop = *isop;
  return cache.emplace(key, solve(std::move(model))).first->second;
}

double mean_or_sum(const StaticRun &run, int comp, const std::vector<int> &grids, bool mean) {
  const double s = std::accumulate(grids.begin(), grids.end(), 0.0, [&](double sum, int g) {
    return sum + run.disp.at(g)[static_cast<size_t>(comp)];
  });
  return mean ? s / static_cast<double>(grids.size()) : s;
}

/// Every stress output point (centres and corners) of the CPENTA15s.
std::vector<std::array<double, 6>> stress_points(const SolverResults &res) {
  std::vector<std::array<double, 6>> pts;
  for (const auto &ss : res.subcases.at(0).solid_stresses) {
    if (ss.etype != ElementType::CPENTA15)
      continue;
    pts.push_back({ss.sx, ss.sy, ss.sz, ss.sxy, ss.syz, ss.szx});
    std::transform(ss.nodal.begin(), ss.nodal.end(), std::back_inserter(pts), [](const auto &p) {
      return std::array<double, 6>{p.sx, p.sy, p.sz, p.sxy, p.syz, p.szx};
    });
  }
  return pts;
}

/// Largest deviation of the displacements from the field u(x).
template <class F> double max_error(const StaticRun &run, F exact) {
  double err = 0.0;
  for (const auto &[g, d] : run.disp) {
    const Vec3 &x = run.model.node(NodeId{g}).position;
    err = std::max(err, (Eigen::Vector3d(d[0], d[1], d[2]) - exact(x)).cwiseAbs().maxCoeff());
  }
  return err;
}

/// A 4 x 1 x 1 rod along x of 2 x 4 x 1 CPENTA15s (each unit square of the
/// x-y plane split into two triangles, extruded along z), nu = 0, with the
/// transverse displacements suppressed: a one-dimensional rod, fixed in x
/// at x = 0.
std::string rod_deck(const std::string &head, const std::string &extra) {
  constexpr int nx = 4;
  const auto id = [](int i, int j, int k) { return 1 + i + (2 * nx + 1) * (j + 3 * k); };
  std::string elems;
  std::set<int> used;
  int eid = 1;
  for (int c = 0; c < nx; ++c) {
    const std::array<std::array<int, 2>, 4> q{{{2 * c, 0}, {2 * c + 2, 0}, {2 * c + 2, 2}, {2 * c, 2}}};
    for (const auto &t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
      std::array<std::array<int, 3>, 6> cor{};
      for (std::size_t v = 0; v < 3; ++v) {
        cor[v] = {q[static_cast<std::size_t>(t[v])][0], q[static_cast<std::size_t>(t[v])][1], 0};
        cor[v + 3] = {cor[v][0], cor[v][1], 2};
      }
      static constexpr std::array<std::array<int, 2>, 9> kEdges{
          {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 4}, {2, 5}, {3, 4}, {4, 5}, {5, 3}}};
      std::vector<int> g;
      std::transform(cor.begin(), cor.end(), std::back_inserter(g),
                     [&](const auto &p) { return id(p[0], p[1], p[2]); });
      for (const auto &e : kEdges) {
        const auto &a = cor[static_cast<std::size_t>(e[0])], &b = cor[static_cast<std::size_t>(e[1])];
        g.push_back(id((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2));
      }
      used.insert(g.begin(), g.end());
      elems += std::format("CPENTA,{},1,{},{},{},{},{},{}\n,{},{},{},{},{},{},{},{}\n,{}\n", eid++,
                           g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10],
                           g[11], g[12], g[13], g[14]);
    }
  }
  std::string b = head + "BEGIN BULK\nPSOLID,1,1\nMAT1,1,1.0E7,,0.0,1.0E-3\n" + extra;
  for (int k = 0; k <= 2; ++k)
    for (int j = 0; j <= 2; ++j)
      for (int i = 0; i <= 2 * nx; ++i)
        if (used.count(id(i, j, k))) {
          b += std::format("GRID,{},,{:#},{:#},{:#}\n", id(i, j, k), 0.5 * i, 0.5 * j, 0.5 * k);
          b += std::format("SPC1,1,{},{}\n", i == 0 ? "123" : "23", id(i, j, k));
        }
  return b + elems + "ENDDATA\n";
}

} // namespace

TEST(Penta15Reference, ThinShellBenchmarksMatchThePrototypeAndBeatTheStandardElement) {
  // One element through the thickness, each CHEXA20 of the hexa20 decks
  // split into two wedges whose triangles lie in the shell surface.  `proto`
  // and `full` are the numpy prototype's assumed-strain and standard
  // elements (tools/research/penta15_prototype/ref_values.py); the shell-theory
  // reference follows.  Triangles converge more slowly than the CHEXA20 on
  // the inextensional hemisphere and cylinder: the assumed strain gives
  // 33% / 69% of the reference at 8x8 (standard 12% / 47%; the CHEXA20
  // 98% / 96%) and 68% / 86% at 12x12, close to 3x2 reduced integration
  // (38% / 70%, 73% / 87%), which has three spurious modes per element.
  const std::vector<int> tw{25, 38, 63, 76, 101, 114, 127, 140, 165, 178, 203, 216, 241};
  struct Case {
    const char *deck;
    int comp;
    std::vector<int> grids;
    bool mean;
    double proto, full, reference, min_percent;
  };
  const std::vector<Case> cases{
      {"CPENTA15_pinched_hemisphere_n08", 0, {1, 226, 307}, true, 3.067468176750e-02,
       1.121124586184e-02, 0.094, 32.5},
      {"CPENTA15_pinched_hemisphere_n12", 0, {1, 482, 651}, true, 6.422569127073e-02,
       3.711030036822e-02, 0.094, 68.0},
      {"CPENTA15_pinched_cylinder_n08", 2, {1, 226, 307}, true, -1.265263589842e-05,
       -8.655416438815e-06, -1.8248e-5, 69.0},
      {"CPENTA15_pinched_cylinder_n12", 2, {1, 482, 651}, true, -1.576145023279e-05,
       -1.331286421426e-05, -1.8248e-5, 86.0},
      {"CPENTA15_scordelis_lo", 2, {209, 298, 515}, false, -8.875014654171e-01,
       -8.499663219010e-01, -0.9072, 97.5},
      {"CPENTA15_twisted_beam_inplane", 2, tw, false, 6.981790498104e-02, 6.946630426204e-02,
       0.070512, 98.9},
      {"CPENTA15_twisted_beam_outofplane", 1, tw, false, 2.269837980720e-02,
       2.260222335108e-02, 0.022802, 99.5},
      {"CPENTA15_plate_ss", 2, {1, 226, 307}, false, -1.324941761922e-01, -1.310497581330e-01,
       -0.133083, 99.5},
  };
  for (const Case &c : cases) {
    const double v = mean_or_sum(static_run(c.deck), c.comp, c.grids, c.mean);
    const double vf =
        mean_or_sum(static_run(c.deck, SolidFormulation::Full), c.comp, c.grids, c.mean);
    // The hemisphere has cond(K) eps ~ 1e-7.
    EXPECT_NEAR(v, c.proto, 2e-6 * std::abs(c.proto)) << c.deck;
    EXPECT_NEAR(vf, c.full, 2e-6 * std::abs(c.full)) << c.deck;
    EXPECT_GT(100.0 * v / c.reference, c.min_percent) << c.deck;
  }
}

TEST(Penta15Reference, CurvedDistortedPatchIsExact) {
  // The unit cube in 16 wedges (two layers of 2x2 squares, alternating
  // diagonals) with every interior grid, corner or midside, moved randomly;
  // u = 1e-3 (2x + y + z, x + 2y + z, x + y + 2z) / 2 on the boundary.
  // Exact displacement at every grid, and the constant stress (E = 2e5,
  // nu = 0.3: 500 normal, 76.92 shear) at the centre and corners of every
  // element; for the default and the FULL element, and with the midside
  // grids of two interior edges omitted.
  // The return type is spelled out: left to deduction it is an Eigen product
  // expression that refers to the temporary vector, which is gone on return.
  const auto exact = [](const Vec3 &x) -> Eigen::Vector3d {
    return Eigen::Vector3d(2 * x.x + x.y + x.z, x.x + 2 * x.y + x.z, x.x + x.y + 2 * x.z) * 0.5e-3;
  };
  const double E = 2e5, nu = 0.3;
  const double sn = E / ((1 + nu) * (1 - 2 * nu)) * ((1 - nu) * 1e-3 + 2 * nu * 1e-3);
  const double ss = E / (2 * (1 + nu)) * 1e-3;
  for (const char *deck : {"patch_15_default", "patch_15_FULL", "patch_15_omitted"}) {
    const StaticRun &run = static_run(deck);
    EXPECT_LT(max_error(run, exact) / 1e-3, 1e-12) << deck;
    const auto pts = stress_points(run.results);
    ASSERT_EQ(pts.size(), 16u * 7u) << deck;
    double ds = 0.0;
    for (const auto &s : pts)
      for (std::size_t i = 0; i < 6; ++i)
        ds = std::max(ds, std::abs(s[i] - (i < 3 ? sn : ss)));
    EXPECT_LT(ds / sn, 1e-9) << deck;
  }
}

TEST(Penta15Reference, Pload4OnTriangularAndQuadrilateralFacesGivesTheExactStress) {
  // The distorted unit cube on rollers (x = 0, y = 0, z = 0), PLOAD4 100 on
  // its top triangular faces, selected by G1 alone (G3/G4 blank, as Nastran
  // requires for a CPENTA triangle), and 40 on its x = 1 quadrilateral
  // faces, by G1 and the diagonally opposite corner.  Positive pressure acts
  // into the element: sigma_xx = -40, sigma_zz = -100, the rest zero, and
  // u = (-40 + 100 nu, 40 nu + 100 nu, -100 + 40 nu) / E (x, y, z) exactly.
  const StaticRun &run = static_run("pressure_15");
  const double E = 2e5, nu = 0.3;
  const Eigen::Vector3d strain((-40.0 + 100.0 * nu) / E, (40.0 * nu + 100.0 * nu) / E,
                               (-100.0 + 40.0 * nu) / E);
  EXPECT_LT(max_error(run, [&](const Vec3 &x) {
              return Eigen::Vector3d(strain(0) * x.x, strain(1) * x.y, strain(2) * x.z);
            }) / (100.0 / E),
            1e-11);
  const auto pts = stress_points(run.results);
  ASSERT_EQ(pts.size(), 16u * 7u);
  for (const auto &s : pts) {
    EXPECT_NEAR(s[0], -40.0, 1e-9 * 100.0);
    EXPECT_NEAR(s[2], -100.0, 1e-9 * 100.0);
    for (std::size_t i : {1u, 3u, 4u, 5u})
      EXPECT_NEAR(s[i], 0.0, 1e-9 * 100.0);
  }
}

TEST(Penta15Reference, LameCylinderIsFreeOfVolumetricLocking) {
  // The CHEXA20 Lame decks (a = 1, b = 2, internal pressure 1, plane strain,
  // distorted 4x6 mesh) split into wedges with triangles in the r-theta
  // plane: exact radial displacement at r = a.  At nu = 0.4999 the standard
  // element locks (95.7%); the B-bar onto the linear wedge does not.
  for (const auto &[deck, exact, tol] : {std::tuple{"cyl_15_0.3", 1.906667e-6, 2e-3},
                                         std::tuple{"cyl_15_0.4999", 1.999967e-6, 3e-3}}) {
    for (const auto isop : {std::optional<SolidFormulation>{}, std::optional{SolidFormulation::Full}}) {
      const StaticRun &run = static_run(deck, isop);
      double s = 0.0;
      int n = 0;
      for (const auto &[g, d] : run.disp) {
        const Vec3 &x = run.model.node(NodeId{g}).position;
        const double r = std::hypot(x.x, x.y);
        if (std::abs(r - 1.0) < 1e-6) {
          s += (d[0] * x.x + d[1] * x.y) / r;
          ++n;
        }
      }
      ASSERT_GT(n, 0) << deck;
      if (!isop)
        EXPECT_NEAR(s / n, exact, tol * exact) << deck;
      else if (exact > 1.95e-6)
        EXPECT_LT(s / n, 0.97 * exact) << deck << ": the FULL element should lock";
    }
  }
}

TEST(Penta15Reference, LinearTemperatureFieldIsStressFree) {
  // T = 20 + (30, -50, 80) . x on a sheared and stretched (affine) 16-wedge
  // block, statically determinate: the thermal strain alpha T I is
  // compatible (its displacement is quadratic), so both formulations give
  // zero stress at every output point (E alpha dT is up to about 30).
  for (const auto isop : {std::optional<SolidFormulation>{}, std::optional{SolidFormulation::Full}}) {
    const auto pts = stress_points(static_run("gradient_15", isop).results);
    ASSERT_EQ(pts.size(), 16u * 7u);
    double smax = 0.0;
    for (const auto &s : pts)
      smax = std::max(smax, std::abs(*std::max_element(s.begin(), s.end(), [](double a, double b) {
        return std::abs(a) < std::abs(b);
      })));
    EXPECT_LT(smax, 1e-9);
  }
}

TEST(Penta15Reference, MatchesMscNastranOnACurvedConstantStressDeck) {
  // MYSTRAN_Validation's nas_s30_penta (Mecway deck; MSC Nastran 2024.2
  // reference F06): two CPENTA6 and two CPENTA15 (PSOLID IN = 3, ISOP =
  // FULL) with an off-centre midside grid (18, 24), loaded by FORCEs that
  // give sigma_yy = 1.712199e4.  MSC's displacements of the CPENTA15 grids,
  // to its printed digits.  The default formulation gives the same: the
  // state is a constant stress.  The FORCEs carry about ten digits, so the
  // other stress components are up to about 1e-9 sigma_yy rather than zero;
  // the FULL element reproduces even those to about five digits (element 2
  // centre sigma_xx -2.06938e-6, MSC -2.069359e-6; at G9 1.76433e-5, MSC
  // 1.764335e-5).
  const std::map<int, std::array<double, 3>> msc{
      {9, {0.0, 3.424398e-07, 0.0}},
      {10, {-1.369759e-07, 3.424398e-07, 0.0}},
      {11, {-1.369759e-07, 3.424398e-07, -1.369759e-07}},
      {12, {-2.739519e-08, 3.424398e-07, -1.369759e-07}},
      {14, {-1.369759e-07, 0.0, 0.0}},
      {15, {-1.369759e-07, 0.0, -1.369759e-07}},
      {16, {-2.739519e-08, 0.0, -1.369759e-07}},
      {17, {-8.218556e-08, 3.424398e-07, -1.369759e-07}},
      {18, {-2.353261e-08, 3.424398e-07, -6.848797e-08}},
      {19, {-6.848797e-08, 3.424398e-07, -6.848797e-08}},
      {20, {-1.369759e-07, 1.712199e-07, -1.369759e-07}},
      {21, {-2.739519e-08, 1.712199e-07, -1.369759e-07}},
      {22, {0.0, 1.712199e-07, 0.0}},
      {23, {-8.218556e-08, 0.0, -1.369759e-07}},
      {24, {-2.353261e-08, 0.0, -6.848797e-08}},
      {25, {-6.848797e-08, 0.0, -6.848797e-08}},
      {26, {-6.848797e-08, 3.424398e-07, 0.0}},
      {27, {-1.369759e-07, 3.424398e-07, -6.848797e-08}},
      {28, {-1.369759e-07, 1.712199e-07, 0.0}},
      {29, {-6.848797e-08, 0.0, 0.0}},
      {30, {-1.369759e-07, 0.0, -6.848797e-08}},
  };
  for (const auto isop : {std::optional<SolidFormulation>{}, std::optional{SolidFormulation::EAS}}) {
    const StaticRun &run = static_run("nas_s30_penta", isop);
    for (const auto &[g, u] : msc)
      for (std::size_t k = 0; k < 3; ++k)
        EXPECT_NEAR(run.disp.at(g)[k], u[k], 1e-13) << "grid " << g << " T" << k + 1;
    const auto pts = stress_points(run.results);
    ASSERT_EQ(pts.size(), 2u * 7u);
    for (const auto &s : pts) {
      EXPECT_NEAR(s[1], 1.712199e4, 0.5e-6 * 1.712199e4);
      for (std::size_t i : {0u, 2u, 3u, 4u, 5u})
        EXPECT_NEAR(s[i], 0.0, 2e-9 * 1.712199e4); // MSC's reach 1.76e-5
    }
  }
}

TEST(Penta15Reference, RodUnderGravityIsExact) {
  // The rod (E = 1e7, rho = 1e-3, nu = 0, length 4) fixed at x = 0, gravity
  // g = 100 along +x: u = rho g (L x - x^2 / 2) / E is quadratic, so the
  // quadratic wedges reproduce it at every grid, and sigma_xx =
  // rho g (L - x) at every output point, through the consistent body load.
  const std::string head = "SOL 101\nCEND\nDISPLACEMENT = ALL\nSTRESS = ALL\nLOAD = 1\nSPC = 1\n";
  const double rho = 1e-3, g = 100.0, L = 4.0, E = 1e7;
  const StaticRun run = solve(BdfParser::parse_string(rod_deck(head, "GRAV,1,,100.,1.,0.,0.\n")));
  EXPECT_LT(max_error(run, [&](const Vec3 &x) {
              return Eigen::Vector3d(rho * g * (L * x.x - 0.5 * x.x * x.x) / E, 0.0, 0.0);
            }) / (rho * g * L * L / (2 * E)),
            1e-11);
  for (const auto &ssr : run.results.subcases.at(0).solid_stresses) {
    double xc = 0.0;
    int n = 0;
    for (const auto &p : ssr.nodal) {
      const double x = run.model.node(p.node).position.x;
      EXPECT_NEAR(p.sx, rho * g * (L - x), 1e-9 * rho * g * L) << "element " << ssr.eid.value;
      xc += x;
      ++n;
    }
    // The centre (L1 = L2 = 1/3) is the corner centroid.
    EXPECT_NEAR(ssr.sx, rho * g * (L - xc / n), 1e-9 * rho * g * L) << "element " << ssr.eid.value;
  }
}

TEST(Penta15Reference, RodFrequenciesWithConsistentAndLumpedMass) {
  // Longitudinal modes of the fixed-free rod: f_n = (2n - 1) / (4 L)
  // sqrt(E / rho) = 6250, 18750 Hz.  Four quadratic elements along the
  // length.  Here Bbar = B (the strain is linear along the rod), so the
  // consistent mass gives upper bounds, within 1e-4 and 2e-3.  The HRZ
  // lumped mass (PARAM,COUPMASS,-1) gives lower ones: within 1% for the
  // first mode, and 8% low for the second, the O(h^2) accuracy of lumped
  // quadratic elements.
  const double f1 = std::sqrt(1.0e7 / 1.0e-3) / 16.0;
  for (const auto &[param, tol1, tol2] :
       {std::tuple{"", 1e-4, 2e-3}, std::tuple{"PARAM,COUPMASS,-1\n", 1e-2, 0.1}}) {
    Model model = BdfParser::parse_string(
        rod_deck("SOL 103\nCEND\nMETHOD = 1\nSPC = 1\n", std::string("EIGRL,1,,,2\n") + param));
    ModalSolver solver(std::make_unique<SpectraEigensolverBackend>());
    const auto res = solver.solve(model);
    const auto &modes = res.subcases.at(0).modes;
    ASSERT_GE(modes.size(), 2u);
    EXPECT_NEAR(modes[0].cycles_per_sec, f1, tol1 * f1) << param;
    EXPECT_NEAR(modes[1].cycles_per_sec, 3.0 * f1, tol2 * 3.0 * f1) << param;
    const bool lumped = std::string(param).empty() == false;
    for (std::size_t i = 0; i < 2; ++i) {
      const double exact = (2.0 * static_cast<double>(i) + 1.0) * f1;
      if (lumped)
        EXPECT_LT(modes[i].cycles_per_sec, exact) << "mode " << i + 1;
      else
        EXPECT_GT(modes[i].cycles_per_sec, exact) << "mode " << i + 1;
    }
  }
}
