#include <gtest/gtest.h>

#include "solver/eigensolver_backend.hpp"
#include "lumped_beam_problem.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <string_view>
#include <variant>
#include <vector>

namespace {

Eigen::SparseMatrix<double> make_tridiagonal_stiffness(int n) {
    Eigen::SparseMatrix<double> K(n, n);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<std::size_t>(3 * n - 2));
    for (int i = 0; i < n; ++i) {
        triplets.emplace_back(i, i, 2.0);
        if (i > 0) {
            triplets.emplace_back(i, i - 1, -1.0);
            triplets.emplace_back(i - 1, i, -1.0);
        }
    }
    K.setFromTriplets(triplets.begin(), triplets.end());
    return K;
}

Eigen::SparseMatrix<double> make_diagonal_mass(int n, double start,
                                               double step) {
    Eigen::SparseMatrix<double> M(n, n);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        triplets.emplace_back(i, i, start + step * static_cast<double>(i));
    M.setFromTriplets(triplets.begin(), triplets.end());
    return M;
}

Eigen::SparseMatrix<double> lower_triangle_only(
    const Eigen::SparseMatrix<double>& mat) {
    Eigen::SparseMatrix<double> lower(mat.template triangularView<Eigen::Lower>());
    lower.makeCompressed();
    return lower;
}

} // namespace

TEST(SpectraEigensolverBackend, NameIdentifiesUnderlyingDirectSolver) {
    EXPECT_NE(vibestran::SpectraEigensolverBackend{}.name().find("LDL^T library"),
              std::string_view::npos);
    const auto name =
        vibestran::SpectraEigensolverBackend{vibestran::ShiftInvertFactorization::Eigen}.name();
    const bool is_accel = name.find("Accelerate") != std::string_view::npos;
    const bool is_cholmod = name.find("CHOLMOD") != std::string_view::npos;
    const bool is_eigen = name.find("Eigen") != std::string_view::npos;
    EXPECT_TRUE(is_accel || is_cholmod || is_eigen)
        << "Unexpected backend name: " << name;
}

// Sylvester's law of inertia: K - sigma M has as many negative pivots as there are eigenvalues
// below sigma. At sigma = 2 the whole diagonal of K - sigma M is exactly zero, so every pivot
// there has to be 2 x 2. An even n keeps every eigenvalue off 2.
TEST(ShiftMatrixInertia, NegativePivotsCountTheEigenvaluesBelowTheShift) {
    constexpr int n = 20;
    const Eigen::SparseMatrix<double> K = make_tridiagonal_stiffness(n);
    const Eigen::SparseMatrix<double> I = make_diagonal_mass(n, 1.0, 0.0);
    std::vector<double> eigenvalues;
    for (int k = 1; k <= n; ++k)
        eigenvalues.push_back(2.0 - 2.0 * std::cos(k * std::numbers::pi / (n + 1)));
    for (const double shift : {-1.0, 0.01, 0.5, 1.3, 2.0, 2.9, 3.99, 5.0}) {
        SCOPED_TRACE(shift);
        const Eigen::SparseMatrix<double> matrix = K - shift * I;
        const Eigen::SparseMatrix<double> lower = matrix.triangularView<Eigen::Lower>();
        const auto expected = std::ranges::count_if(eigenvalues, [shift](double e) { return e < shift; });
        for (const bool indefinite : {false, true}) {
            vibestran::FactorOptions options;
            options.indefinite = indefinite;
            vibestran::LdltSolverBackend library;
            auto factor = library.factor(vibestran::lower_csr(lower), options);
            ASSERT_TRUE(std::holds_alternative<std::unique_ptr<vibestran::LinearFactor>>(factor));
            const auto pivots = std::get<std::unique_ptr<vibestran::LinearFactor>>(factor)->pivot_report();
            ASSERT_TRUE(pivots.has_value());
            EXPECT_EQ(pivots->negative_pivots, expected);
            EXPECT_TRUE(pivots->held_rows.empty());
        }
    }
}

TEST(SpectraEigensolverBackend, TheFactorizationsFindTheSameModesAcrossAnInteriorShift) {
    using vibestran::ShiftInvertFactorization;
    // Massless rotations, and a shift between modes 2 and 3 that leaves K - sigma M indefinite.
    const auto beam = vibestran::test::make_lumped_beam_problem(24);
    const double sigma = 0.5 * (beam.reference_eigenvalues(1) + beam.reference_eigenvalues(2));
    vibestran::SpectraEigensolverBackend library{ShiftInvertFactorization::Ldlt};
    vibestran::SpectraEigensolverBackend other{ShiftInvertFactorization::Eigen};
    const auto a = library.solve(beam.K, beam.M, 4, sigma);
    const auto b = other.solve(beam.K, beam.M, 4, sigma);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t mode = 0; mode < a.size(); ++mode) {
        EXPECT_NEAR(a[mode].eigenvalue, b[mode].eigenvalue, 1e-8 * std::abs(b[mode].eigenvalue));
        EXPECT_NEAR(a[mode].eigenvalue, beam.reference_eigenvalues(static_cast<Eigen::Index>(mode)),
                    1e-8 * beam.reference_eigenvalues(static_cast<Eigen::Index>(mode)));
    }
    // Being indefinite is what the shift asks for: it takes no warning, and the two modes
    // under it show up as the negative pivots.
    EXPECT_TRUE(library.notices().take().empty());
    ASSERT_TRUE(library.last_pivot_report().has_value());
    EXPECT_EQ(library.last_pivot_report()->negative_pivots, 2);
    EXPECT_FALSE(other.last_pivot_report().has_value());
}

TEST(SpectraEigensolverBackend, TridiagonalAnalyticalEigenvaluesMatch) {
    constexpr int n = 20;
    constexpr int nd = 5;

    const Eigen::SparseMatrix<double> K = make_tridiagonal_stiffness(n);
    const Eigen::SparseMatrix<double> M = make_diagonal_mass(n, 1.0, 0.0);

    const auto pairs = vibestran::SpectraEigensolverBackend{}.solve(K, M, nd, -1.0);

    ASSERT_EQ(static_cast<int>(pairs.size()), nd);
    for (int mode = 0; mode < nd; ++mode) {
        const double k = static_cast<double>(mode + 1);
        const double expected =
            2.0 - 2.0 * std::cos(k * std::numbers::pi / static_cast<double>(n + 1));
        EXPECT_NEAR(pairs[static_cast<std::size_t>(mode)].eigenvalue, expected, 1e-10)
            << "Analytical eigenvalue mismatch for mode " << mode + 1;
    }
}

TEST(SpectraEigensolverBackend, LowerTriangularStorageMatchesFullStorage) {
    constexpr int n = 24;
    constexpr int nd = 6;

    const Eigen::SparseMatrix<double> K_full = make_tridiagonal_stiffness(n);
    const Eigen::SparseMatrix<double> M_full = make_diagonal_mass(n, 1.0, 0.05);
    const Eigen::SparseMatrix<double> K_lower = lower_triangle_only(K_full);
    const Eigen::SparseMatrix<double> M_lower = lower_triangle_only(M_full);

    vibestran::SpectraEigensolverBackend backend;
    const auto full_pairs = backend.solve(K_full, M_full, nd, -1.0);
    const auto lower_pairs = backend.solve(K_lower, M_lower, nd, -1.0);

    ASSERT_EQ(static_cast<int>(full_pairs.size()), nd);
    ASSERT_EQ(static_cast<int>(lower_pairs.size()), nd);

    for (int mode = 0; mode < nd; ++mode) {
        const auto& full = full_pairs[static_cast<std::size_t>(mode)];
        const auto& lower = lower_pairs[static_cast<std::size_t>(mode)];

        EXPECT_NEAR(full.eigenvalue, lower.eigenvalue, 1e-10)
            << "Eigenvalue mismatch for mode " << mode + 1;

        const double m_inner =
            std::abs(full.eigenvector.dot(M_full * lower.eigenvector));
        EXPECT_NEAR(m_inner, 1.0, 1e-8)
            << "Mass-normalised eigenvector mismatch for mode " << mode + 1;
    }
}

TEST(SpectraEigensolverBackend, MasslessDofsAreCondensedExactly) {
  // Lumped-mass beam: rotations are massless, so M is only semi-definite.
  // Every returned pair must be a genuine eigenpair of the full problem
  // (no spurious Ritz values, none missed, rotations recovered), matching
  // the dense Schur-complement reference.
  const auto p = vibestran::test::make_lumped_beam_problem(12);
  const std::vector<int> massed = vibestran::massed_dof_indices(p.M);
  ASSERT_EQ(massed.size(), 12u);
  for (int i = 0; i < 12; ++i)
    EXPECT_EQ(massed[static_cast<size_t>(i)], 2 * i);

  vibestran::SpectraEigensolverBackend backend;
  const int nd = 8;
  const auto pairs = backend.solve(p.K, p.M, nd, -1.0);
  ASSERT_EQ(static_cast<int>(pairs.size()), nd);
  for (int i = 0; i < nd; ++i) {
    const auto &ep = pairs[static_cast<size_t>(i)];
    const double ref = p.reference_eigenvalues(i);
    EXPECT_NEAR(ep.eigenvalue, ref, 1e-9 * ref) << "mode " << i;
    const Eigen::VectorXd kx = p.K.selfadjointView<Eigen::Lower>() * ep.eigenvector;
    const Eigen::VectorXd mx = p.M.selfadjointView<Eigen::Lower>() * ep.eigenvector;
    EXPECT_LT((kx - ep.eigenvalue * mx).norm(), 1e-9 * kx.norm()) << "mode " << i;
    // Bending modes rotate: the massless components must be recovered.
    double rotation = 0.0;
    for (int k = 1; k < ep.eigenvector.size(); k += 2)
      rotation = std::max(rotation, std::abs(ep.eigenvector(k)));
    EXPECT_GT(rotation, 1e-6 * ep.eigenvector.cwiseAbs().maxCoeff());
  }
}

TEST(SpectraEigensolverBackend, RequestingAllFiniteModesReturnsEveryOne) {
  // Only the massed DOFs give finite eigenvalues.  Asking for at least that
  // many returns every finite mode (via the exact dense condensed solve,
  // since Spectra needs nd < n) and no invented ones.
  const auto p = vibestran::test::make_lumped_beam_problem(5);
  vibestran::SpectraEigensolverBackend backend;
  const auto pairs = backend.solve(p.K, p.M, 9, -1.0);
  ASSERT_EQ(pairs.size(), 5u);
  for (int i = 0; i < 5; ++i) {
    const auto &ep = pairs[static_cast<size_t>(i)];
    EXPECT_NEAR(ep.eigenvalue, p.reference_eigenvalues(i),
                1e-10 * p.reference_eigenvalues(i));
    const Eigen::VectorXd kx = p.K.selfadjointView<Eigen::Lower>() * ep.eigenvector;
    const Eigen::VectorXd mx = p.M.selfadjointView<Eigen::Lower>() * ep.eigenvector;
    EXPECT_LT((kx - ep.eigenvalue * mx).norm(), 1e-9 * kx.norm());
    EXPECT_NEAR(ep.eigenvector.dot(mx), 1.0, 1e-12);
  }
}

TEST(SpectraEigensolverBackend, SingleDofProblemIsSolved) {
  // A one-DOF spring-mass (k = 50, m = 2) has lambda = k/m = 25; Spectra
  // alone cannot solve n = 1.
  Eigen::SparseMatrix<double> K(1, 1), M(1, 1);
  K.insert(0, 0) = 50.0;
  M.insert(0, 0) = 2.0;
  vibestran::SpectraEigensolverBackend backend;
  const auto pairs = backend.solve(K, M, 1, -1.0);
  ASSERT_EQ(pairs.size(), 1u);
  EXPECT_NEAR(pairs[0].eigenvalue, 25.0, 1e-12);
  EXPECT_NEAR(std::abs(pairs[0].eigenvector(0)), 1.0 / std::sqrt(2.0), 1e-12);
}
