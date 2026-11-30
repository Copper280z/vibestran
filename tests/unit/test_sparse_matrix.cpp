// tests/unit/test_sparse_matrix.cpp
// Tests for SparseMatrixBuilder: verifies that add() and triplets() accumulate
// entries correctly, and that build_csr() produces the expected structure.
// Also verifies the LdltSolverBackend::name() identification string.

#include <gtest/gtest.h>
#include <map>
#ifdef HAVE_TBB
#include <tbb/task_arena.h>
#endif
#include "core/release_storage.hpp"
#include "core/sparse_matrix.hpp"
#include "solver/solver_backend.hpp"
#include "core/dof_map.hpp"
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace vibestran;

// ── SparseMatrixBuilder::add and triplets (only used in tests) ────────────────

TEST(SparseMatrixBuilder, AddSingleTriplet) {
    SparseMatrixBuilder builder(3);
    builder.add(0, 0, 5.0);
    const auto& t = builder.triplets();
    ASSERT_EQ(t.size(), 1u);
    EXPECT_EQ(t[0].row, 0);
    EXPECT_EQ(t[0].col, 0);
    EXPECT_DOUBLE_EQ(t[0].value, 5.0);
}

TEST(SparseMatrixBuilder, AddMultipleTriplets) {
    SparseMatrixBuilder builder(4);
    builder.add(0, 0, 1.0);
    builder.add(1, 1, 2.0);
    builder.add(2, 2, 3.0);
    builder.add(0, 2, -0.5);
    const auto& t = builder.triplets();
    EXPECT_EQ(t.size(), 4u);
}

TEST(SparseMatrixBuilder, TripletsAccumulateDuplicates) {
    // Duplicate entries in triplets are summed on build_csr(),
    // but triplets() should return them as-is (pre-finalization).
    SparseMatrixBuilder builder(2);
    builder.add(0, 0, 3.0);
    builder.add(0, 0, 4.0);
    const auto& t = builder.triplets();
    ASSERT_EQ(t.size(), 2u);
    // Both entries present; their sum (7.0) will appear in the assembled matrix
    double sum = t[0].value + t[1].value;
    EXPECT_DOUBLE_EQ(sum, 7.0);
}

TEST(SparseMatrixBuilder, BuildCsrFromAddEntriesCorrect) {
    // 2×2 diagonal matrix: K = diag(3, 5)
    SparseMatrixBuilder builder(2);
    builder.add(0, 0, 3.0);
    builder.add(1, 1, 5.0);
    auto csr = builder.build_csr();
    EXPECT_EQ(csr.n, 2);
    EXPECT_EQ(csr.nnz, 2);
    ASSERT_EQ(csr.row_ptr.size(), 3u);
    EXPECT_EQ(csr.row_ptr[0], 0);
    EXPECT_EQ(csr.row_ptr[1], 1);
    EXPECT_EQ(csr.row_ptr[2], 2);
}

TEST(SparseMatrixBuilder, MergeFromCombinesThreadLocalTriplets) {
    SparseMatrixBuilder builder(3);
    SparseMatrixBuilder local_a(3, 0);
    SparseMatrixBuilder local_b(3, 0);

    local_a.add(0, 0, 1.25);
    local_a.add(1, 2, -2.0);
    local_b.add(0, 0, 0.75);
    local_b.add(2, 1, 3.5);

    builder.merge_from(std::move(local_a));
    builder.merge_from(std::move(local_b));

    auto csr = builder.build_csr();
    ASSERT_EQ(csr.row_ptr.size(), 4u);
    EXPECT_EQ(csr.nnz, 3);

    EXPECT_EQ(csr.row_ptr[0], 0);
    EXPECT_EQ(csr.row_ptr[1], 1);
    EXPECT_EQ(csr.row_ptr[2], 2);
    EXPECT_EQ(csr.row_ptr[3], 3);

    EXPECT_EQ(csr.col_ind[0], 0);
    EXPECT_DOUBLE_EQ(csr.values[0], 2.0);
    EXPECT_EQ(csr.col_ind[1], 2);
    EXPECT_DOUBLE_EQ(csr.values[1], -2.0);
    EXPECT_EQ(csr.col_ind[2], 1);
    EXPECT_DOUBLE_EQ(csr.values[2], 3.5);
}

// Duplicates are summed in insertion order, and floating-point addition does not
// associate: 1e16 + 1 - 1e16 is 0 one way and 1 another. So this sees any change of
// order, whichever part or group the terms arrived in.
TEST(SparseMatrixBuilder, BuildCsrSumsInInsertionOrderAcrossPartsAndThreads) {
    constexpr int kRows = 40000;
    const auto build = [] {
        SparseMatrixBuilder builder(kRows);
        for (int part = 0; part < 50; ++part) {
            SparseMatrixBuilder local(kRows);
            for (int row = 0; row < kRows; ++row) {
                const double sign = part % 2 == 0 ? 1.0 : -1.0;
                local.add(row, row, sign * 1e16);
                local.add(row, row, part + 1.0);
                if (row > 0) local.add(row, (row * 7 + part) % row, 1.0 / (part + row));
            }
            builder.merge_from(std::move(local));
            builder.add(part, part, 0.25);
        }
        return builder.build_csr();
    };
    const auto parallel = build();

    // The serial sum of the same triplets in the same order.
    std::vector<std::map<int, double>> expected(kRows);
    for (int part = 0; part < 50; ++part) {
        for (int row = 0; row < kRows; ++row) {
            const double sign = part % 2 == 0 ? 1.0 : -1.0;
            expected[row][row] += sign * 1e16;
            expected[row][row] += part + 1.0;
            if (row > 0) expected[row][(row * 7 + part) % row] += 1.0 / (part + row);
        }
        expected[part][part] += 0.25;
    }
    EXPECT_TRUE(parallel.stores_lower_triangle_only());
    for (int row = 0; row < kRows; ++row) {
        const int first = parallel.row_ptr[row];
        ASSERT_EQ(parallel.row_ptr[row + 1] - first, int(expected[row].size())) << row;
        int at = first;
        for (const auto& [column, value] : expected[row]) {
            ASSERT_EQ(parallel.col_ind[at], column) << row;
            ASSERT_EQ(parallel.values[at], value) << row;
            ++at;
        }
    }
#ifdef HAVE_TBB
    SparseMatrixBuilder::CsrData serial;
    tbb::task_arena(1).execute([&] { serial = build(); });
    EXPECT_TRUE(serial.values == parallel.values);
    EXPECT_TRUE(serial.col_ind == parallel.col_ind);
    EXPECT_TRUE(serial.row_ptr == parallel.row_ptr);
#endif
}

// A matrix too large for its triplets to be held at once is assembled a window of rows
// at a time: every pass adds the same triplets in the same order, each keeps one
// window's, and the windows' rows are joined. That must be the matrix built at once,
// to the bit. The sums here do not associate (see above), so a window that summed its
// duplicates in another order, or lost or gained a triplet at its edge, would show.
TEST(SparseMatrixBuilder, RowsBuiltByWindowsJoinToTheMatrixBuiltAtOnce) {
    constexpr int kRows = 4000;
    // What assembly does: a builder per chunk of elements, merged in order.
    const auto fill = [](int first, int last) {
        SparseMatrixBuilder builder(kRows);
        builder.keep_rows(first, last);
        for (int part = 0; part < 30; ++part) {
            SparseMatrixBuilder local(kRows);
            local.keep_rows(first, last);
            for (int row = 0; row < kRows; ++row) {
                const double sign = part % 2 == 0 ? 1.0 : -1.0;
                local.add(row, row, sign * 1e16);
                local.add(row, row, part + 1.0);
                if (row > 0) local.add(row, (row * 7 + part) % row, 1.0 / (part + row));
            }
            // An element whose equations lie in different windows, one of them
            // constrained, with a zero entry, which is not stored.
            const std::array<int32_t, 4> dofs{(part * 131) % kRows, CONSTRAINED_DOF, (part * 977 + 5) % kRows, kRows - 1 - part};
            std::array<double, 16> ke{};
            for (std::size_t k = 0; k < ke.size(); ++k) ke[k] = 0.5 + double(k) + 0.125 * part;
            ke[2 * 4 + 0] = ke[0 * 4 + 2] = 0.0;
            local.add_element_stiffness(dofs, ke);
            builder.merge_from(std::move(local));
            builder.add(part, part, 0.25);
        }
        return builder;
    };
    const auto whole = fill(0, kRows).build_csr();
    ASSERT_TRUE(whole.stores_lower_triangle_only());

    // Windows of one row, of a few, and of most of the matrix.
    for (const std::vector<int>& edges : {std::vector<int>{0, 1, 2, 700, 701, 2500, kRows}, std::vector<int>{0, 3999, kRows},
                                          std::vector<int>{0, kRows}}) {
        std::vector<SparseMatrixBuilder::RowBlock> blocks;
        for (std::size_t w = 0; w + 1 < edges.size(); ++w) {
            blocks.push_back(fill(edges[w], edges[w + 1]).build_rows(edges[w], edges[w + 1]));
            EXPECT_EQ(blocks.back().first_row, edges[w]);
            EXPECT_EQ(blocks.back().row_ptr.size(), std::size_t(edges[w + 1] - edges[w]) + 1);
        }
        const auto joined = SparseMatrixBuilder::join_rows(kRows, std::move(blocks));
        EXPECT_EQ(joined.n, whole.n);
        EXPECT_EQ(joined.nnz, whole.nnz);
        EXPECT_EQ(joined.symmetry, whole.symmetry);
        EXPECT_TRUE(joined.row_ptr == whole.row_ptr);
        EXPECT_TRUE(joined.col_ind == whole.col_ind);
        ASSERT_EQ(joined.values.size(), whole.values.size());
        EXPECT_EQ(std::memcmp(joined.values.data(), whole.values.data(), whole.values.size() * sizeof(double)), 0);
    }
}

// One entry right of the diagonal makes the matrix full, whichever window it is in.
TEST(SparseMatrixBuilder, JoinedRowsAreFullWhenAnyWindowHasAnEntryAboveTheDiagonal) {
    const auto fill = [](int first, int last) {
        SparseMatrixBuilder builder(6);
        builder.keep_rows(first, last);
        for (int row = 0; row < 6; ++row) builder.add(row, row, 2.0);
        builder.add(4, 1, -1.0);
        builder.add(1, 4, -1.0);
        return builder;
    };
    std::vector<SparseMatrixBuilder::RowBlock> blocks;
    blocks.push_back(fill(0, 3).build_rows(0, 3));
    blocks.push_back(fill(3, 6).build_rows(3, 6));
    EXPECT_TRUE(blocks[0].has_upper);
    EXPECT_FALSE(blocks[1].has_upper);
    const auto joined = SparseMatrixBuilder::join_rows(6, std::move(blocks));
    const auto whole = fill(0, 6).build_csr();
    EXPECT_FALSE(joined.stores_lower_triangle_only());
    EXPECT_TRUE(joined.row_ptr == whole.row_ptr);
    EXPECT_TRUE(joined.col_ind == whole.col_ind);
    EXPECT_TRUE(joined.values == whole.values);
}

// Blocks that leave rows out, or come out of order, are a mistake in the caller that
// would otherwise give a matrix with rows silently empty or misplaced.
// join_rows() promises the matrix and one block at its peak, not the matrix twice, which
// holds only if a block's arrays are given back as they are copied. Assigning {} to a
// vector empties it and keeps its allocation, so that is what release_storage() is for.
TEST(SparseMatrixBuilder, ReleaseStorageGivesBackTheAllocation) {
    std::vector<double> values(4096, 1.0);
    std::vector<int> columns(4096, 7);
    release_storage(values);
    release_storage(columns);
    EXPECT_TRUE(values.empty());
    EXPECT_EQ(values.capacity(), 0u);
    EXPECT_TRUE(columns.empty());
    EXPECT_EQ(columns.capacity(), 0u);
}

TEST(SparseMatrixBuilder, JoinRowsRejectsBlocksThatAreNotTheWholeMatrixInOrder) {
    const auto block = [](int first, int last) {
        SparseMatrixBuilder builder(6);
        builder.keep_rows(first, last);
        for (int row = 0; row < 6; ++row) builder.add(row, row, 1.0);
        return builder.build_rows(first, last);
    };
    const auto join = [&](const std::vector<std::pair<int, int>>& ranges) {
        std::vector<SparseMatrixBuilder::RowBlock> blocks;
        for (const auto& [first, last] : ranges) blocks.push_back(block(first, last));
        return SparseMatrixBuilder::join_rows(6, std::move(blocks));
    };
    EXPECT_EQ(join({{0, 2}, {2, 6}}).nnz, 6);
    EXPECT_THROW((void)join({{0, 2}, {3, 6}}), std::invalid_argument); // row 2 missing
    EXPECT_THROW((void)join({{2, 6}, {0, 2}}), std::invalid_argument); // out of order
    EXPECT_THROW((void)join({{0, 2}, {2, 5}}), std::invalid_argument); // last row missing
    EXPECT_THROW((void)join({{0, 4}, {2, 6}}), std::invalid_argument); // rows 2 and 3 twice
}

TEST(SparseMatrixBuilder, BuildCsrOfNothingHasEmptyRows) {
    SparseMatrixBuilder builder(3);
    const auto csr = builder.build_csr();
    EXPECT_EQ(csr.nnz, 0);
    EXPECT_EQ(csr.row_ptr, (std::vector<int>{0, 0, 0, 0}));
}

TEST(SparseMatrixBuilder, BuildCsrNoticesEntriesAboveTheDiagonal) {
    SparseMatrixBuilder lower(2), full(2);
    lower.add(1, 0, 1.0);
    full.add(0, 1, 1.0);
    EXPECT_TRUE(lower.build_csr().stores_lower_triangle_only());
    EXPECT_FALSE(full.build_csr().stores_lower_triangle_only());
}

TEST(SparseMatrixBuilder, ElementAssemblyBuildsLowerTriangleCsr) {
    SparseMatrixBuilder builder(2);
    const std::array<int32_t, 2> dofs = {0, 1};
    const std::array<double, 4> ke = {
        4.0, -1.5,
       -1.5,  3.0,
    };

    builder.add_element_stiffness(dofs, ke);
    auto csr = builder.build_csr();

    EXPECT_TRUE(csr.stores_lower_triangle_only());
    EXPECT_EQ(csr.nnz, 3);
    ASSERT_EQ(csr.row_ptr.size(), 3u);
    EXPECT_EQ(csr.row_ptr[0], 0);
    EXPECT_EQ(csr.row_ptr[1], 1);
    EXPECT_EQ(csr.row_ptr[2], 3);

    EXPECT_EQ(csr.col_ind[0], 0);
    EXPECT_DOUBLE_EQ(csr.values[0], 4.0);
    EXPECT_EQ(csr.col_ind[1], 0);
    EXPECT_DOUBLE_EQ(csr.values[1], -1.5);
    EXPECT_EQ(csr.col_ind[2], 1);
    EXPECT_DOUBLE_EQ(csr.values[2], 3.0);
}

TEST(SparseMatrixBuilder, LowerTriangleMatvecMatchesExpandedSymmetric) {
    SparseMatrixBuilder builder(2);
    const std::array<int32_t, 2> dofs = {0, 1};
    const std::array<double, 4> ke = {
        4.0, -1.5,
       -1.5,  3.0,
    };

    builder.add_element_stiffness(dofs, ke);
    auto lower = builder.build_csr();
    auto full = lower.expanded_symmetric();

    const std::array<double, 2> x = {2.0, -1.0};
    const auto y_lower = lower.multiply(x);
    const auto y_full = full.multiply(x);

    EXPECT_TRUE(lower.stores_lower_triangle_only());
    EXPECT_FALSE(full.stores_lower_triangle_only());
    EXPECT_EQ(full.nnz, 4);
    ASSERT_EQ(y_lower.size(), 2u);
    ASSERT_EQ(y_full.size(), 2u);
    EXPECT_DOUBLE_EQ(y_lower[0], 9.5);
    EXPECT_DOUBLE_EQ(y_lower[1], -6.0);
    EXPECT_EQ(y_lower, y_full);
}

TEST(SparseMatrixBuilder, LowerTriangleExtractsSymmetricStorageFromFullCsr) {
    SparseMatrixBuilder builder(3);
    builder.add(0, 0, 4.0);
    builder.add(0, 1, -1.0);
    builder.add(1, 0, -1.0);
    builder.add(1, 1, 3.0);
    builder.add(1, 2, -2.0);
    builder.add(2, 1, -2.0);
    builder.add(2, 2, 5.0);

    auto full = builder.build_csr();
    auto lower = full.lower_triangle();

    EXPECT_FALSE(full.stores_lower_triangle_only());
    EXPECT_TRUE(lower.stores_lower_triangle_only());
    EXPECT_EQ(lower.n, 3);
    EXPECT_EQ(lower.nnz, 5);
    ASSERT_EQ(lower.row_ptr.size(), 4u);
    EXPECT_EQ(lower.row_ptr[0], 0);
    EXPECT_EQ(lower.row_ptr[1], 1);
    EXPECT_EQ(lower.row_ptr[2], 3);
    EXPECT_EQ(lower.row_ptr[3], 5);

    EXPECT_EQ(lower.col_ind[0], 0);
    EXPECT_DOUBLE_EQ(lower.values[0], 4.0);
    EXPECT_EQ(lower.col_ind[1], 0);
    EXPECT_DOUBLE_EQ(lower.values[1], -1.0);
    EXPECT_EQ(lower.col_ind[2], 1);
    EXPECT_DOUBLE_EQ(lower.values[2], 3.0);
    EXPECT_EQ(lower.col_ind[3], 1);
    EXPECT_DOUBLE_EQ(lower.values[3], -2.0);
    EXPECT_EQ(lower.col_ind[4], 2);
    EXPECT_DOUBLE_EQ(lower.values[4], 5.0);
}

TEST(SparseMatrixBuilder, SizeReturnsConstructorArg) {
    SparseMatrixBuilder builder(42);
    EXPECT_EQ(builder.size(), 42);
}

// ── LdltSolverBackend::name (only used in tests) ─────────────────────────────

TEST(LdltSolverBackend, NameIsNonEmpty) {
    LdltSolverBackend backend;
    EXPECT_FALSE(backend.name().empty());
}

TEST(EigenSolverBackend, NameIdentifiesEigenBackend) {
    EigenSolverBackend backend;
    // The name must identify the underlying factorization so log output is
    // meaningful.  When SuiteSparse is available the name is "SuiteSparse
    // CHOLMOD (CPU)"; otherwise "Eigen SimplicialLLT (CPU)".
    const auto n = backend.name();
    const bool is_accel   = n.find("Accelerate") != std::string_view::npos;
    const bool is_cholmod = n.find("CHOLMOD") != std::string_view::npos;
    const bool is_eigen   = n.find("Eigen")   != std::string_view::npos;
    EXPECT_TRUE(is_accel || is_cholmod || is_eigen)
        << "Unexpected backend name: " << n;
}
