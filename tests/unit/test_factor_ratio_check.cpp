#include <gtest/gtest.h>

#include "core/factor_ratio_check.hpp"

#include <Eigen/SparseCholesky>
#include <stdexcept>
#include <vector>

using namespace vibestran;

TEST(FactorRatioCheckPolicy, OnlyALimitInTheDeckMovesTheFatalLimit) {
    Model model;
    const auto defaults = build_factor_ratio_check_policy(model, "", "K");
    EXPECT_DOUBLE_EQ(defaults.maxratio, 1.0e7);
    EXPECT_DOUBLE_EQ(defaults.fatal_ratio, kDefaultFatalRatio);
    EXPECT_GT(defaults.fatal_ratio, 6.6e9);  // the highest healthy deck measured
    EXPECT_LT(defaults.fatal_ratio, 1.39e12); // the lowest singular one

    model.params["MAXRATIO"] = "1.+3";
    const auto lower = build_factor_ratio_check_policy(model, "", "K");
    EXPECT_DOUBLE_EQ(lower.maxratio, 1.0e3);
    EXPECT_DOUBLE_EQ(lower.fatal_ratio, 1.0e3);
}

TEST(FactorRatioCheckPolicy, DefaultsAreStrictAndFatal) {
    Model model;
    const FactorRatioCheckPolicy policy =
        build_factor_ratio_check_policy(model, "[subcase 1]", "stiffness matrix");

    EXPECT_DOUBLE_EQ(policy.maxratio, 1.0e7);
    EXPECT_TRUE(policy.fatal);
    EXPECT_EQ(policy.context, "[subcase 1]");
    EXPECT_EQ(policy.matrix_name, "stiffness matrix");
}

TEST(FactorRatioCheckPolicy, LenientModeWithoutExplicitBailoutWarns) {
    Model model;
    model.params["CHECKMODE"] = "LENIENT";

    const FactorRatioCheckPolicy policy =
        build_factor_ratio_check_policy(model, "[modal sc 1]", "shift matrix");

    EXPECT_DOUBLE_EQ(policy.maxratio, 1.0e7);
    EXPECT_FALSE(policy.fatal);
    EXPECT_EQ(policy.context, "[modal sc 1]");
    EXPECT_EQ(policy.matrix_name, "shift matrix");
}

TEST(FactorRatioCheckPolicy, StrictNegativeBailoutWarns) {
    Model model;
    model.params["BAILOUT"] = "-1";

    const FactorRatioCheckPolicy policy =
        build_factor_ratio_check_policy(model, "[subcase 2]", "stiffness matrix");

    EXPECT_FALSE(policy.fatal);
}

TEST(FactorRatioCheck, ReportsExceededRatio) {
    const std::vector<double> matrix_diag{100.0, 2.0, 3.0};
    const std::vector<double> factor_diag{1.0, 1.0, 2.0};

    const FactorRatioCheckResult result =
        evaluate_factor_ratio_check(matrix_diag, factor_diag, 50.0);

    EXPECT_EQ(result.status, FactorRatioCheckStatus::RatioExceeded);
    EXPECT_DOUBLE_EQ(result.max_ratio, 100.0);
    EXPECT_EQ(result.row_1based, 1);
    EXPECT_DOUBLE_EQ(result.matrix_diag, 100.0);
    EXPECT_DOUBLE_EQ(result.factor_diag, 1.0);
}

TEST(FactorRatioCheck, ReportsNonPositiveFactorDiagonal) {
    const std::vector<double> matrix_diag{10.0, 20.0, 30.0};
    const std::vector<double> factor_diag{1.0, 0.0, 5.0};

    const FactorRatioCheckResult result =
        evaluate_factor_ratio_check(matrix_diag, factor_diag, 1.0e7);

    EXPECT_EQ(result.status, FactorRatioCheckStatus::NonPositiveFactorDiagonal);
    EXPECT_EQ(result.row_1based, 2);
    EXPECT_DOUBLE_EQ(result.matrix_diag, 20.0);
    EXPECT_DOUBLE_EQ(result.factor_diag, 0.0);
}

TEST(FactorRatioCheck, RejectsMismatchedDiagonalLengths) {
    const std::vector<double> matrix_diag{1.0, 2.0};
    const std::vector<double> factor_diag{1.0};

    EXPECT_THROW(
        evaluate_factor_ratio_check(matrix_diag, factor_diag, 1.0e7),
        std::invalid_argument);
}

// A grounded spring of stiffness 4 in series with a stiff spring s. Eliminating row 0 first,
// D = (s, 4), so the largest K_ii/D_i is (s + 4)/4 at row 1, while the Cholesky diagonal is
// (sqrt(s), 2). The check must see D whichever factor it is given: an LLT factor's diagonal,
// passed as it was, made the ratio (s + 4)/2, too high by L_ii, and on a near-singular row
// too low by the same factor.
TEST(FactorRatioCheck, LltAndLdltFactorsGiveTheSameRatio) {
    const double s = 1.0e8;
    Eigen::SparseMatrix<double> K(2, 2);
    K.insert(0, 0) = s;
    K.insert(1, 0) = -s;
    K.insert(0, 1) = -s;
    K.insert(1, 1) = s + 4.0;
    K.makeCompressed();
    using Natural = Eigen::NaturalOrdering<int>;
    const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Natural> llt(K);
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Natural> ldlt(K);
    ASSERT_EQ(llt.info(), Eigen::Success);
    ASSERT_EQ(ldlt.info(), Eigen::Success);

    const std::vector<double> k_diag{s, s + 4.0};
    const Eigen::VectorXd l = llt.matrixL().toDense().diagonal();
    const Eigen::VectorXd d = ldlt.vectorD();
    const auto from_llt = evaluate_factor_ratio_check(
        k_diag, cholesky_pivots(std::vector<double>(l.data(), l.data() + l.size())), 1.0e7);
    const auto from_ldlt = evaluate_factor_ratio_check(
        k_diag, std::vector<double>(d.data(), d.data() + d.size()), 1.0e7);

    EXPECT_NEAR(from_ldlt.max_ratio / ((s + 4.0) / 4.0), 1.0, 1e-9);
    EXPECT_EQ(from_ldlt.row_1based, 2);
    EXPECT_EQ(from_ldlt.status, FactorRatioCheckStatus::RatioExceeded);
    EXPECT_NEAR(from_llt.max_ratio / from_ldlt.max_ratio, 1.0, 1e-9);
    EXPECT_EQ(from_llt.row_1based, from_ldlt.row_1based);
    EXPECT_NEAR(from_llt.factor_diag / 4.0, 1.0, 1e-9);
    EXPECT_EQ(from_llt.status, from_ldlt.status);
}
