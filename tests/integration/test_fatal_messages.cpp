// tests/integration/test_fatal_messages.cpp
// Results that can't be trusted are still written, under a fatal message at the top of the
// F06: a singular K, a K_ii/D_i past its limit, a solution that does not carry the load, and
// a failed solve. PARAM,BAILOUT,-1 turns what it covers into warnings.

#include "core/exceptions.hpp"
#include "io/bdf_parser.hpp"
#include "io/op2_writer.hpp"
#include "io/results.hpp"
#include "solver/heat_transfer_steady.hpp"
#include "solver/linear_static.hpp"
#include "solver/modal.hpp"
#include "solver/solver_backend.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

using namespace vibestran;

namespace {

const std::string kHeader = "SOL 101\nCEND\nSPC = 1\nLOAD = 1\nDISPLACEMENT = ALL\nBEGIN BULK\n";

/// A rod along x, clamped in translation at grid 1 and pulled at grid 2. With J and no
/// rotation held, it can spin about its axis: R1 at the two grids is a free torsion spring.
std::string spinning_rod(const std::string &extra) {
    return kHeader + extra +
           "MAT1,1,1.+7,,0.3\nPROD,1,1,2.,1.\nGRID,1,,0.,0.,0.\nGRID,2,,10.,0.,0.\n"
           "CROD,1,1,1,2\nSPC1,1,123,1\nSPC1,1,23,2\nFORCE,1,2,0,100.,1.,0.,0.\n";
}
const std::string kTorque = "MOMENT,1,2,0,5.,1.,0.,0.\n";

/// Grid 1 hangs from grid 2 by a spring of stiffness s, and grid 2 is grounded by a spring
/// of stiffness 1, so K_ii/D_i is s + 1.
std::string stiff_on_soft(double s, const std::string &extra = "") {
    return kHeader + extra +
           std::format("GRID,1,,0.,0.,0.,,23456\nGRID,2,,1.,0.,0.,,23456\nCELAS2,1,{:.1f},1,1,2,1\n"
                       "CELAS2,2,1.,2,1\nFORCE,1,1,0,3.,1.,0.,0.\nENDDATA\n",
                       s);
}

SolverResults solve(const std::string &deck, std::unique_ptr<SolverBackend> backend = nullptr) {
    Model model = BdfParser::parse_string(deck);
    LinearStaticSolver solver(backend ? std::move(backend) : std::make_unique<LdltSolverBackend>());
    return solver.solve(model);
}

bool any_contains(const std::vector<std::string> &messages, const std::string &text) {
    return std::ranges::any_of(messages, [&](const std::string &m) { return m.find(text) != std::string::npos; });
}

double displacement(const SubCaseResults &r, int grid, int component) {
    const auto it = std::ranges::find(r.displacements, NodeId{grid}, &NodeDisplacement::node);
    if (it == r.displacements.end())
        throw std::runtime_error(std::format("no displacement at grid {}", grid));
    return it->d[component];
}

std::string read(const std::filesystem::path &path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

} // namespace

TEST(FatalMessages, AHealthyModelHasNone) {
    const auto results = solve(stiff_on_soft(10.0));
    EXPECT_TRUE(results.summary.fatals.empty());
    EXPECT_TRUE(results.summary.notices.empty());
    EXPECT_NEAR(displacement(results.subcases.at(0), 1, 0), 3.0 / 10.0 + 3.0, 1e-12);
}

TEST(FatalMessages, AnUnloadedMechanismIsFatalButItsResultsAreRightAndWritten) {
    const auto results = solve(spinning_rod("") + "ENDDATA\n");
    ASSERT_EQ(results.summary.fatals.size(), 1u) << results.summary.fatals[0];
    const std::string &fatal = results.summary.fatals[0];
    EXPECT_NE(fatal.find("Subcase 1"), std::string::npos) << fatal;
    EXPECT_NE(fatal.find("singular"), std::string::npos) << fatal;
    EXPECT_TRUE(fatal.find("grid 1 R1") != std::string::npos || fatal.find("grid 2 R1") != std::string::npos)
        << fatal;
    // The stretch does not depend on the free spin: u = F L / (E A).
    const auto &r = results.subcases.at(0);
    EXPECT_NEAR(displacement(r, 2, 0), 100.0 * 10.0 / (1e7 * 2.0), 1e-12);
    EXPECT_DOUBLE_EQ(displacement(r, 1, 3), 0.0);
    EXPECT_DOUBLE_EQ(displacement(r, 2, 3), 0.0);
}

TEST(FatalMessages, ALoadedMechanismIsAlsoReportedAsNotCarryingTheLoad) {
    const auto results = solve(spinning_rod(kTorque) + "ENDDATA\n");
    EXPECT_TRUE(any_contains(results.summary.fatals, "singular"));
    EXPECT_TRUE(any_contains(results.summary.fatals, "does not equilibrate the load"));
}

TEST(FatalMessages, BailoutTurnsSingularityAndResidualIntoWarnings) {
    const auto results = solve(spinning_rod("PARAM,BAILOUT,-1\n" + kTorque) + "ENDDATA\n");
    EXPECT_TRUE(results.summary.fatals.empty());
    EXPECT_TRUE(any_contains(results.summary.notices, "singular"));
    EXPECT_TRUE(any_contains(results.summary.notices, "does not equilibrate the load"));
}

TEST(FatalMessages, RatioIsAWarningAboveMaxratioAndFatalAboveTheSingularLimit) {
    const auto warned = solve(stiff_on_soft(1e9));
    EXPECT_TRUE(warned.summary.fatals.empty());
    ASSERT_TRUE(any_contains(warned.summary.notices, "K_ii/D_i"));
    EXPECT_TRUE(any_contains(warned.summary.notices, "MAXRATIO"));
    // Which grid carries the ratio depends on the elimination order, but it is one of these.
    EXPECT_TRUE(any_contains(warned.summary.notices, "grid 1 T1") || any_contains(warned.summary.notices, "grid 2 T1"));

    const auto fatal = solve(stiff_on_soft(1e12));
    ASSERT_EQ(fatal.summary.fatals.size(), 1u);
    EXPECT_NE(fatal.summary.fatals[0].find("K_ii/D_i"), std::string::npos) << fatal.summary.fatals[0];
    // Not singular, only past the limit: the answer is still written, and right.
    EXPECT_NEAR(displacement(fatal.subcases.at(0), 2, 0), 3.0, 1e-2);

    const auto bailed = solve(stiff_on_soft(1e12, "PARAM,BAILOUT,-1\n"));
    EXPECT_TRUE(bailed.summary.fatals.empty());
    EXPECT_TRUE(any_contains(bailed.summary.notices, "K_ii/D_i"));
}

TEST(FatalMessages, MaxratioInTheDeckIsWhereTheDeckStops) {
    const auto lower = solve(stiff_on_soft(1e5, "PARAM,MAXRATIO,1.+3\n"));
    EXPECT_TRUE(any_contains(lower.summary.fatals, "K_ii/D_i"));
    const auto higher = solve(stiff_on_soft(1e12, "PARAM,MAXRATIO,1.+13\n"));
    EXPECT_TRUE(higher.summary.fatals.empty());
    EXPECT_FALSE(any_contains(higher.summary.notices, "K_ii/D_i"));
}

TEST(FatalMessages, PcgOnALoadedMechanismIsFatalThoughItsErrorEstimateCannotSeeIt) {
    const auto results = solve(spinning_rod(kTorque) + "ENDDATA\n", std::make_unique<CpuPCGSolverBackend>());
    EXPECT_FALSE(results.summary.fatals.empty());
}

namespace {

/// Throws on its first solve, like a direct solver that stops.
class FailsOnce final : public SolverBackend {
public:
    std::vector<double> solve(const SparseMatrixBuilder::CsrData &K, const std::vector<double> &F,
                              const FactorRatioCheckPolicy *policy) override {
        if (!failed_) {
            failed_ = true;
            throw SolverError("the factorization stopped");
        }
        return inner_.solve(K, F, policy);
    }
    std::string_view name() const noexcept override { return "fails once"; }

private:
    bool failed_{false};
    LdltSolverBackend inner_;
};

} // namespace

TEST(FatalMessages, AFailedSolveEndsItsSubcaseNotTheRunAndTheFilesAreStillWritten) {
    Model model = BdfParser::parse_string(
        "SOL 101\nCEND\nSPC = 1\nDISPLACEMENT = ALL\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  LOAD = 2\nBEGIN BULK\n"
        "GRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.,,23456\nCELAS2,1,1000.,1,1,2,1\n"
        "FORCE,1,2,0,10.,1.,0.,0.\nFORCE,2,2,0,20.,1.,0.,0.\nENDDATA\n");
    LinearStaticSolver solver(std::make_unique<FailsOnce>());
    const SolverResults results = solver.solve(model);
    ASSERT_EQ(results.summary.fatals, std::vector<std::string>{"Subcase 1: the factorization stopped"});
    ASSERT_EQ(results.subcases.size(), 2u);
    EXPECT_TRUE(results.subcases[0].displacements.empty());
    EXPECT_NEAR(displacement(results.subcases[1], 2, 0), 0.02, 1e-12);

    const auto dir = std::filesystem::temp_directory_path() / "vibestran_fatal_messages";
    std::filesystem::create_directories(dir);
    const auto f06 = dir / "failed.f06";
    F06Writer::write(results, model, f06);
    Op2Writer::write(results, model, dir / "failed.op2");
    const std::string text = read(f06);
    const auto fatal = text.find("*** FATAL: Subcase 1: the factorization stopped");
    ASSERT_NE(fatal, std::string::npos);
    EXPECT_LT(fatal, text.find(" BUILD"));
    EXPECT_LT(fatal, text.find(" SOLVER"));
    EXPECT_NE(text.find("D I S P L A C E M E N T"), std::string::npos);
    std::filesystem::remove_all(dir);
}

TEST(FatalMessages, HeatLoadOnAConductanceWithNoPrescribedTemperatureIsFatal) {
    const std::string bulk = "BEGIN BULK\nMAT4,1,50.\nPROD,1,1,2.0\nGRID,1,,0.,0.,0.\nGRID,2,,10.,0.,0.\nCROD,1,1,1,2\n"
                             "SLOAD,1,2,100.\nENDDATA\n";
    Model model = BdfParser::parse_string("SOL 153\nCEND\nLOAD = 1\n" + bulk);
    HeatTransferSteadySolver solver(std::make_unique<LdltSolverBackend>());
    const SolverResults results = solver.solve(model);
    EXPECT_TRUE(any_contains(results.summary.fatals, "conductance matrix"));
    EXPECT_TRUE(any_contains(results.summary.fatals, "does not balance the heat load"));
}

namespace {

// The modes of a fixed-fixed chain of `masses` unit masses on springs of 1000, along x:
// lambda_k = 1000 (2 - 2 cos(k pi / (masses + 1))). extra: further bulk data.
std::string chain(int masses, int nd, double v1 = 0.0, const std::string& extra = "") {
    std::string text = "SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nDISPLACEMENT = ALL\nBEGIN BULK\n";
    text += v1 > 0.0 ? std::format("EIGRL,1,{},,{}\n", v1, nd) : std::format("EIGRL,1,,,{}\n", nd);
    for (int g = 0; g <= masses + 1; ++g)
        text += std::format("GRID,{},,{:#}.,0.,0.,,23456\n", g + 1, g);
    for (int g = 1; g <= masses + 1; ++g)
        text += std::format("CELAS2,{},1000.,{},1,{},1\n", g, g, g + 1);
    for (int g = 1; g <= masses; ++g)
        text += std::format("CONM2,{},{},,1.\n", 100 + g, g + 1);
    text += std::format("SPC1,1,1,1,{}\n", masses + 2);
    return text + extra + "ENDDATA\n";
}

double chain_eigenvalue(int masses, int k) {
    return 1000.0 * (2.0 - 2.0 * std::cos(k * std::numbers::pi / (masses + 1)));
}

double frequency(double eigenvalue) { return std::sqrt(eigenvalue) / (2.0 * std::numbers::pi); }

// Rods along x free to spin together about their axis, on lumped translational mass: a
// mechanism of the massless rows only. With hold, the mechanism is removed.
std::string spinning_rods(int nd, bool hold, const std::string& extra = "") {
    return std::format(
        "SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nDISPLACEMENT = ALL\nBEGIN BULK\nPARAM,COUPMASS,-1\n"
        "EIGRL,1,,,{}\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,2.,0.,0.\nGRID,4,,3.,0.,0.\n"
        "CROD,1,1,1,2\nCROD,2,1,2,3\nCROD,3,1,3,4\nPROD,1,1,1.,1.\nMAT1,1,1.+7,,.3,.1\n"
        "CONM2,10,2,,1.\nCONM2,11,3,,1.\nCONM2,12,4,,1.\nSPC1,1,123,1\nSPC1,1,23,2,3,4\n{}{}ENDDATA\n",
        nd, hold ? "SPC1,1,4,1,2,3,4\n" : "", extra);
}

// The same rods along a slanted line, which turns the mechanism's zero pivot into rounding.
std::string slanted_rods() {
    return "SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nDISPLACEMENT = ALL\nBEGIN BULK\nPARAM,COUPMASS,-1\n"
           "EIGRL,1,,,2\nGRID,1,,0.,0.,0.\nGRID,2,,.8,.6,0.\nGRID,3,,1.6,1.2,0.\nGRID,4,,2.4,1.8,0.\n"
           "CROD,1,1,1,2\nCROD,2,1,2,3\nCROD,3,1,3,4\nPROD,1,1,1.,1.\nMAT1,1,1.+7,,.3,.1\n"
           "CONM2,10,2,,1.\nCONM2,11,3,,1.\nCONM2,12,4,,1.\nSPC1,1,123,1\nSPC1,1,3,2,3,4\n"
           "RBE2,50,2,12,3,4\nENDDATA\n";
}

/// Solves properly, then changes the modes it reports, to stand for a solver that went wrong.
class Tampered final : public EigensolverBackend {
public:
    explicit Tampered(std::function<void(std::vector<EigenPair>&)> change) : change_(std::move(change)) {}
    std::vector<EigenPair> solve(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& M,
                                 int nd, double sigma, const FactorRatioCheckPolicy* policy) override {
        auto pairs = inner_.solve(K, M, nd, sigma, policy);
        change_(pairs);
        return pairs;
    }
    std::optional<PivotReport> last_pivot_report() const override { return inner_.last_pivot_report(); }
    std::string name() const override { return "tampered"; }

private:
    std::function<void(std::vector<EigenPair>&)> change_;
    SpectraEigensolverBackend inner_;
};

class FailsOnceModal final : public EigensolverBackend {
public:
    std::vector<EigenPair> solve(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& M,
                                 int nd, double sigma, const FactorRatioCheckPolicy* policy) override {
        if (!failed_) {
            failed_ = true;
            throw SolverError("the eigensolve stopped");
        }
        return inner_.solve(K, M, nd, sigma, policy);
    }
    std::string name() const override { return "fails once"; }

private:
    bool failed_{false};
    SpectraEigensolverBackend inner_;
};

ModalSolverResults run_modal(const std::string& deck, std::unique_ptr<EigensolverBackend> backend =
                                                          std::make_unique<SpectraEigensolverBackend>()) {
    const Model model = BdfParser::parse_string(deck);
    ModalSolver solver(std::move(backend));
    return solver.solve(model);
}

std::string sturm_line(const ModalSolverResults& results) {
    std::ostringstream out;
    F06Writer::write_modal(results, Model{}, out);
    const std::string text = out.str();
    const auto at = text.find("Sturm count");
    return at == std::string::npos ? "" : text.substr(at, text.find('\n', at) - at);
}

} // namespace

TEST(ModalChecks, TheDefaultShiftHasNoModesBelowIt) {
    const auto results = run_modal(chain(9, 4));
    EXPECT_TRUE(results.summary.fatals.empty());
    ASSERT_EQ(results.subcases.at(0).modes.size(), 4U);
    for (int k = 1; k <= 4; ++k)
        EXPECT_NEAR(results.subcases[0].modes[static_cast<std::size_t>(k - 1)].eigenvalue,
                    chain_eigenvalue(9, k), 1e-7);
    EXPECT_NE(sturm_line(results).find("0 modes below the shift"), std::string::npos) << sturm_line(results);
    EXPECT_NE(sturm_line(results).find("modes above it are not counted"), std::string::npos)
        << sturm_line(results);
}

TEST(ModalChecks, AModeReportedTwiceIsFatal) {
    // What a Lanczos run that lost orthogonality reports: a copy of a mode it already has. Every
    // pair is exact, and V1 between modes 1 and 2 leaves room for one mode below the shift.
    const double v1 = frequency(0.5 * (chain_eigenvalue(9, 1) + chain_eigenvalue(9, 2)));
    const auto results = run_modal(chain(9, 2, v1), std::make_unique<Tampered>([](std::vector<EigenPair>& pairs) {
        pairs.push_back(*std::ranges::min_element(pairs, {}, &EigenPair::eigenvalue));
    }));
    ASSERT_EQ(results.summary.fatals.size(), 1U);
    EXPECT_NE(results.summary.fatals[0].find("finds 1 mode below the shift"), std::string::npos)
        << results.summary.fatals[0];
    EXPECT_NE(results.summary.fatals[0].find("2 were reported there"), std::string::npos)
        << results.summary.fatals[0];
}

namespace {

/// Eigenvalues -6, 0.5 and 10: two grids on a negative spring, with ground springs that keep both
/// diagonals positive, and an oscillator apart. The default shift is just below zero and nearest
/// the 0.5, so ND = 1 finds a good pair and misses the lowest mode.
std::string negative_mode_deck(const std::string& extra = "") {
    return "SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nDISPLACEMENT = ALL\nBEGIN BULK\nEIGRL,1,,,1\n" + extra +
           "GRID,1,,0.,0.,0.,,23456\nGRID,2,,1.,0.,0.,,23456\nGRID,3,,2.,0.,0.,,23456\n"
           "CELAS2,1,-8.,1,1,2,1\nCELAS2,2,10.,1,1\nCELAS2,3,10.,2,1\nCELAS2,4,.5,3,1\n"
           "CONM2,1,1,,1.\nCONM2,2,2,,1.\nCONM2,3,3,,1.\nENDDATA\n";
}

} // namespace

TEST(ModalChecks, AModeUnderTheShiftThatLanczosCannotReachIsFound) {
    const auto results = run_modal(negative_mode_deck());
    ASSERT_EQ(results.subcases.at(0).modes.size(), 1U);
    EXPECT_NEAR(results.subcases[0].modes[0].eigenvalue, 0.5, 1e-9);
    ASSERT_FALSE(results.summary.fatals.empty());
    EXPECT_NE(results.summary.fatals[0].find("the lowest modes are missing"), std::string::npos)
        << results.summary.fatals[0];
}

TEST(ModalChecks, BailoutMakesAFailedCountAWarning) {
    const auto results = run_modal(negative_mode_deck("PARAM,BAILOUT,-1\n"));
    EXPECT_TRUE(results.summary.fatals.empty());
    bool warned = false;
    for (const auto& notice : results.summary.notices)
        warned |= notice.find("the lowest modes are missing") != std::string::npos;
    EXPECT_TRUE(warned);
}

TEST(ModalChecks, AnInteriorShiftCountsTheExactModesBelowIt) {
    // V1 between each pair of modes of the chain. D is that of K - sigma M at V1, so the count is
    // the theorem's, and modes below V1 outside the ND nearest it are no failure.
    for (int k = 1; k <= 8; ++k) {
        SCOPED_TRACE(k);
        const double v1 = frequency(0.5 * (chain_eigenvalue(9, k) + chain_eigenvalue(9, k + 1)));
        const auto results = run_modal(chain(9, 2, v1));
        EXPECT_TRUE(results.summary.fatals.empty());
        ASSERT_EQ(results.subcases.at(0).modes.size(), 2U);
        EXPECT_NEAR(results.subcases[0].modes[0].eigenvalue, chain_eigenvalue(9, k), 1e-7);
        EXPECT_NEAR(results.subcases[0].modes[1].eigenvalue, chain_eigenvalue(9, k + 1), 1e-7);
        const std::string expected = std::format("{} mode{} below the shift", k, k == 1 ? "" : "s");
        EXPECT_NE(sturm_line(results).find(expected), std::string::npos) << sturm_line(results);
        EXPECT_NE(sturm_line(results).find(", 1 reported"), std::string::npos) << sturm_line(results);
    }
}

TEST(ModalChecks, TheModesOfAFreeBodyDoNotDependOnTheUnits) {
    // The same steel plate in N, mm, tonne and in N, m, kg, whose eigenvalues are the same
    // number and whose K and M are not, and in mm, tonne and milliseconds, where they are 1e-6
    // of it. The shift follows K and M, so the solve is the same one.
    const auto plate = [](double size, double E, double rho, int nd) {
        const int across = 5;
        const auto grid = [&](int i, int j, int k) { return 1 + i + (across + 1) * (j + (across + 1) * k); };
        std::string text = std::format(
            "SOL 103\nCEND\nMETHOD = 1\nBEGIN BULK\nEIGRL,1,,,{}\nPSOLID,1,1\nMAT1,1,{:#.8g},,.3,{:#.8g}\n", nd, E, rho);
        for (int k = 0; k <= 1; ++k)
            for (int j = 0; j <= across; ++j)
                for (int i = 0; i <= across; ++i)
                    text += std::format("GRID,{},,{:#.8g},{:#.8g},{:#.8g}\n", grid(i, j, k), 1.3 * i * size, j * size, k * size);
        int element = 1;
        for (int j = 0; j < across; ++j)
            for (int i = 0; i < across; ++i)
                text += std::format("CHEXA,{},1,{},{},{},{},{},{},+\n+,{},{}\n", element++, grid(i, j, 0), grid(i + 1, j, 0),
                                    grid(i + 1, j + 1, 0), grid(i, j + 1, 0), grid(i, j, 1), grid(i + 1, j, 1),
                                    grid(i + 1, j + 1, 1), grid(i, j + 1, 1));
        return text + "ENDDATA\n";
    };
    const auto millimeters = run_modal(plate(10.0, 2e5, 7.85e-9, 20));
    const auto meters = run_modal(plate(0.01, 2e11, 7850.0, 20));
    const auto milliseconds = run_modal(plate(10.0, 2e-1, 7.85e-9, 20));
    for (const auto* results : {&millimeters, &meters, &milliseconds}) {
        EXPECT_TRUE(results->summary.fatals.empty())
            << (results->summary.fatals.empty() ? "" : results->summary.fatals[0]);
        EXPECT_NE(sturm_line(*results).find("0 modes below the shift"), std::string::npos) << sturm_line(*results);
    }
    ASSERT_EQ(millimeters.subcases.at(0).modes.size(), 20U);
    ASSERT_EQ(meters.subcases.at(0).modes.size(), 20U);
    ASSERT_EQ(milliseconds.subcases.at(0).modes.size(), 20U);
    for (std::size_t mode = 6; mode < 20; ++mode) {
        const double hertz = meters.subcases[0].modes[mode].cycles_per_sec;
        EXPECT_NEAR(millimeters.subcases[0].modes[mode].cycles_per_sec, hertz, 1e-9 * hertz);
        EXPECT_NEAR(1e3 * milliseconds.subcases[0].modes[mode].cycles_per_sec, hertz, 1e-9 * hertz);
    }

    // Exactly the six rigid-body modes: their rounding must not read as modes below the shift.
    const auto rigid = run_modal(plate(10.0, 2e5, 7.85e-9, 6));
    EXPECT_TRUE(rigid.summary.fatals.empty()) << (rigid.summary.fatals.empty() ? "" : rigid.summary.fatals[0]);
    ASSERT_EQ(rigid.subcases.at(0).modes.size(), 6U);
    EXPECT_NE(sturm_line(rigid).find("0 modes below the shift of"), std::string::npos) << sturm_line(rigid);
    EXPECT_NE(sturm_line(rigid).find(", 0 reported"), std::string::npos) << sturm_line(rigid);
    EXPECT_LT(rigid.subcases[0].modes[5].cycles_per_sec, 1e-2 * millimeters.subcases[0].modes[6].cycles_per_sec);
}

TEST(ModalChecks, AMechanismWithoutMassIsFatalAndTheFiniteModesStand) {
    // ND = 2 goes through Lanczos and ND = 3, every finite mode, through the dense path. The
    // spin takes no part in any mode, so the mode frequencies are those with it held.
    for (const int nd : {2, 3}) {
        SCOPED_TRACE(nd);
        const auto free = run_modal(spinning_rods(nd, false));
        const auto held = run_modal(spinning_rods(nd, true));
        EXPECT_TRUE(held.summary.fatals.empty());
        ASSERT_EQ(free.summary.fatals.size(), 1U);
        EXPECT_NE(free.summary.fatals[0].find("massless block of K is singular"), std::string::npos)
            << free.summary.fatals[0];
        EXPECT_NE(free.summary.fatals[0].find(" R1"), std::string::npos) << free.summary.fatals[0];
        ASSERT_EQ(free.subcases.at(0).modes.size(), static_cast<std::size_t>(nd));
        ASSERT_EQ(held.subcases.at(0).modes.size(), static_cast<std::size_t>(nd));
        for (std::size_t mode = 0; mode < static_cast<std::size_t>(nd); ++mode)
            EXPECT_NEAR(free.subcases[0].modes[mode].eigenvalue, held.subcases[0].modes[mode].eigenvalue,
                        1e-8 * held.subcases[0].modes[mode].eigenvalue);
        // The dense path makes no factorization of K - sigma M to count with.
        EXPECT_NE(sturm_line(held).find(nd == 2 ? "0 modes below the shift" : "no pivots"), std::string::npos)
            << sturm_line(held);
        EXPECT_NE(sturm_line(free).find("not checked"), std::string::npos) << sturm_line(free);
    }
}

TEST(ModalChecks, AMechanismOfRoundingIsCaughtByItsPivotRatio) {
    const auto results = run_modal(slanted_rods());
    ASSERT_EQ(results.summary.fatals.size(), 1U);
    EXPECT_NE(results.summary.fatals[0].find("massless block of K has K_ii/D_i"), std::string::npos)
        << results.summary.fatals[0];
}

TEST(ModalChecks, BailoutMakesAMechanismWithoutMassAWarning) {
    const auto results = run_modal(spinning_rods(2, false, "PARAM,BAILOUT,-1\n"));
    EXPECT_TRUE(results.summary.fatals.empty());
    EXPECT_EQ(results.subcases.at(0).modes.size(), 2U);
    bool warned = false;
    for (const auto& notice : results.summary.notices)
        warned |= notice.find("massless block of K is singular") != std::string::npos;
    EXPECT_TRUE(warned);
}

TEST(ModalChecks, MasslessRotationsInARigidModeAreNoMechanism) {
    // A free steel bar in mm and tonnes, on lumped mass. Its massless rotations turn with the
    // rigid body, so K's null space reaches them, but they are held by the massed rows: on
    // their own block K is positive definite.
    const auto results = run_modal(
        "SOL 103\nCEND\nMETHOD = 1\nDISPLACEMENT = ALL\nBEGIN BULK\nPARAM,COUPMASS,-1\nEIGRL,1,,,4\n"
        "GRID,1,,0.,0.,0.,,345\nGRID,2,,100.,0.,0.,,345\nGRID,3,,200.,0.,0.,,345\nGRID,4,,300.,0.,0.,,345\n"
        "CBAR,1,1,1,2,0.,1.,0.\nCBAR,2,1,2,3,0.,1.,0.\nCBAR,3,1,3,4,0.,1.,0.\n"
        "PBAR,1,1,100.,833.,833.,1000.\nMAT1,1,2.+5,,.3\n"
        "CONM2,1,1,,1.-3\nCONM2,2,2,,1.-3\nCONM2,3,3,,1.-3\nCONM2,4,4,,1.-3\nENDDATA\n");
    EXPECT_TRUE(results.summary.fatals.empty())
        << (results.summary.fatals.empty() ? "" : results.summary.fatals[0]);
    ASSERT_EQ(results.subcases.at(0).modes.size(), 4U);
    EXPECT_LT(results.subcases[0].modes[2].cycles_per_sec, 1e-2 * results.subcases[0].modes[3].cycles_per_sec);
    EXPECT_NE(sturm_line(results).find("0 modes below the shift"), std::string::npos) << sturm_line(results);
}

TEST(ModalChecks, AWrongEigenpairIsFatalAndBailoutMakesItAWarning) {
    const auto off_by_a_percent = [](std::vector<EigenPair>& pairs) { pairs[0].eigenvalue *= 1.01; };
    const auto results = run_modal(chain(9, 3), std::make_unique<Tampered>(off_by_a_percent));
    ASSERT_EQ(results.summary.fatals.size(), 1U);
    EXPECT_NE(results.summary.fatals[0].find("mode 1"), std::string::npos) << results.summary.fatals[0];
    EXPECT_NE(results.summary.fatals[0].find("not an eigenpair"), std::string::npos) << results.summary.fatals[0];

    const auto bailed = run_modal(chain(9, 3, 0.0, "PARAM,BAILOUT,-1\n"), std::make_unique<Tampered>(off_by_a_percent));
    EXPECT_TRUE(bailed.summary.fatals.empty());
}

TEST(ModalChecks, AFailedEigensolveEndsItsSubcaseNotTheRunAndTheFilesAreStillWritten) {
    std::string deck = chain(5, 2);
    deck.replace(deck.find("BEGIN BULK"), 10, "SUBCASE 1\nSUBCASE 2\nBEGIN BULK");
    const Model model = BdfParser::parse_string(deck);
    ModalSolver solver(std::make_unique<FailsOnceModal>());
    const ModalSolverResults results = solver.solve(model);
    ASSERT_EQ(results.summary.fatals, std::vector<std::string>{"Subcase 1: the eigensolve stopped"});
    ASSERT_EQ(results.subcases.size(), 2U);
    EXPECT_TRUE(results.subcases[0].modes.empty());
    ASSERT_EQ(results.subcases[1].modes.size(), 2U);
    EXPECT_NEAR(results.subcases[1].modes[0].eigenvalue, chain_eigenvalue(5, 1), 1e-8);

    const auto dir = std::filesystem::temp_directory_path() / "vibestran_fatal_messages";
    std::filesystem::create_directories(dir);
    F06Writer::write_modal(results, model, dir / "failed_modal.f06");
    Op2Writer::write_modal(results, model, dir / "failed_modal.op2");
    const std::string text = read(dir / "failed_modal.f06");
    const auto fatal = text.find("*** FATAL: Subcase 1: the eigensolve stopped");
    ASSERT_NE(fatal, std::string::npos);
    EXPECT_LT(fatal, text.find(" BUILD"));
    EXPECT_NE(text.find("R E A L   E I G E N V A L U E S"), std::string::npos);
    EXPECT_GT(std::filesystem::file_size(dir / "failed_modal.op2"), 0U);
}
