// tests/unit/test_amg_products.cpp
// The sparse products of the AMG setup that avoid its largest intermediates
// (amg_products.hpp). They replace AMGCL's, so a hierarchy must come out the same to
// the bit: the same patterns and, in every entry, the same terms summed in the same
// order. The references here are the setup as it was written before.

#include <gtest/gtest.h>
#include "amg_cpu.hpp"
#include "pcg_partition_problem.hpp"
#include "structural_system.hpp"
#include <algorithm>
#include <format>
#include <memory>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace vibestran;
using detail::AmgHostCsr;
using vibestran::test::assemble;

namespace {

// AMGCL's product sums in another order above 16 threads, so the references are
// formed with fewer whatever the machine has.
class Threads {
public:
#ifdef _OPENMP
    explicit Threads(int count) : before_(omp_get_max_threads()) { omp_set_num_threads(count); }
    ~Threads() { omp_set_num_threads(before_); }
    void set(int count) const { omp_set_num_threads(count); }
#else
    explicit Threads(int) {}
    void set(int) const {}
#endif
    Threads(const Threads&) = delete;
    Threads& operator=(const Threads&) = delete;

#ifdef _OPENMP
private:
    int before_;
#endif
};

// A copy of A holding I - M A, times T.
std::shared_ptr<AmgHostCsr> smoothed_by_copy(const AmgHostCsr& a, const std::vector<double>& weights, const AmgHostCsr& t) {
    AmgHostCsr smoother;
    smoother.set_size(a.nrows, a.ncols, false);
    smoother.set_nonzeros(a.nnz);
    std::copy(a.ptr, a.ptr + a.nrows + 1, smoother.ptr);
    std::copy(a.col, a.col + a.nnz, smoother.col);
    for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(a.nrows); ++i)
        for (int j = a.ptr[i]; j < a.ptr[i + 1]; ++j)
            smoother.val[j] = (a.col[j] == i ? 1.0 : 0.0) - weights[std::size_t(i)] * a.val[j];
    auto p = amgcl::backend::product(smoother, t);
    amgcl::backend::sort_rows(*p);
    return p;
}

// All of A P, then R times it.
std::shared_ptr<AmgHostCsr> galerkin_by_two_products(const AmgHostCsr& a, const AmgHostCsr& p, const AmgHostCsr& r) {
    auto c = amgcl::backend::product(r, *amgcl::backend::product(a, p));
    amgcl::backend::sort_rows(*c);
    return c;
}

// A block size no matrix here reaches, so the whole product is one block.
constexpr std::size_t kAllAtOnce = std::size_t(1) << 30;

void expect_same_bits(const AmgHostCsr& got, const AmgHostCsr& expected) {
    ASSERT_EQ(got.nrows, expected.nrows);
    ASSERT_EQ(got.ncols, expected.ncols);
    ASSERT_EQ(got.nnz, expected.nnz);
    ASSERT_TRUE(std::equal(expected.ptr, expected.ptr + expected.nrows + 1, got.ptr));
    ASSERT_TRUE(std::equal(expected.col, expected.col + expected.nnz, got.col));
    // Compared as values: no entry of a product of finite matrices is a NaN.
    const auto different = std::mismatch(expected.val, expected.val + expected.nnz, got.val).first - expected.val;
    EXPECT_EQ(different, std::ptrdiff_t(expected.nnz)) << "first different value at entry " << different;
}

// Every Galerkin product of a hierarchy, against the two products, at block sizes from
// one coarse row at a time to everything at once.
void expect_galerkin_products_match(const detail::AmgHierarchy& h, const Threads& threads) {
    ASSERT_GT(h.levels.size(), 1u);
    for (std::size_t l = 0; l + 1 < h.levels.size(); ++l) {
        const auto& level = h.levels[l];
        const auto expected = galerkin_by_two_products(*level.A, *level.P, *level.R);
        SCOPED_TRACE(std::format("level {} of {} rows", l, level.A->nrows));
        expect_same_bits(*h.levels[l + 1].A, *expected);
        for (const std::size_t block : {std::size_t(1), level.A->nnz / 7 + 1, level.A->nnz}) {
            SCOPED_TRACE(std::format("blocks of {} nonzeros", block));
            expect_same_bits(*detail::amg_galerkin(*level.A, *level.P, *level.R, block), *expected);
        }
        threads.set(1);
        const auto on_one_thread = detail::amg_galerkin(*level.A, *level.P, *level.R, level.A->nnz / 7 + 1);
        threads.set(4);
        expect_same_bits(*on_one_thread, *expected);
    }
}

// A matrix of the AMG's own kind from (row, column, value) entries given in row order.
AmgHostCsr host_csr(std::size_t rows, std::size_t cols, const std::vector<std::tuple<int, int, double>>& entries) {
    AmgHostCsr m;
    m.set_size(rows, cols, true);
    for (const auto& entry : entries) ++m.ptr[std::get<0>(entry) + 1];
    for (std::size_t i = 0; i < rows; ++i) m.ptr[i + 1] += m.ptr[i];
    m.set_nonzeros(entries.size());
    for (std::size_t e = 0; e < entries.size(); ++e) {
        m.col[e] = std::get<1>(entries[e]);
        m.val[e] = std::get<2>(entries[e]);
    }
    return m;
}

// The equations renumbered at random, which leaves no order in which coarse rows near
// in number read rows of A P near in number.
SparseMatrixBuilder::CsrData shuffled(const SparseMatrixBuilder::CsrData& k, unsigned seed) {
    std::vector<int> to(std::size_t(k.n));
    std::iota(to.begin(), to.end(), 0);
    std::ranges::shuffle(to, std::mt19937(seed));
    SparseMatrixBuilder builder(k.n);
    for (int i = 0; i < k.n; ++i)
        for (int j = k.row_ptr[std::size_t(i)]; j < k.row_ptr[std::size_t(i) + 1]; ++j) {
            const int row = to[std::size_t(i)], col = to[std::size_t(k.col_ind[std::size_t(j)])];
            builder.add(std::max(row, col), std::min(row, col), k.values[std::size_t(j)]);
        }
    return builder.build_csr();
}

} // namespace

#ifdef _OPENMP
// A product is several parallel regions, and OpenMP chooses each region's team: a later
// one may have threads the first did not. Such a thread found the marks array it indexes
// empty, because only the first region sized them. Each region now asks for its
// thread's marks: one that is new gets them ready, and one that was there keeps what
// it wrote, which the rows it does next are told apart by.
TEST(AmgProducts, AThreadThatJoinsALaterRegionFindsItsMarksReady) {
    const Threads threads(4);
    const std::size_t columns = 1000;
    auto marks = detail::amg_product_marks();
    ASSERT_GE(marks.size(), 4u);
#pragma omp parallel num_threads(1)
    {
        auto& own = detail::amg_own_marks(marks, columns);
        own.at[7] = 5;
        own.tick = 9;
    }
    int team = 0;
    std::vector<int> sized(4, 0), untouched(4, 0);
#pragma omp parallel num_threads(4)
    {
        const auto thread = std::size_t(omp_get_thread_num());
#pragma omp single
        team = omp_get_num_threads();
        const auto& own = detail::amg_own_marks(marks, columns);
        sized[thread] = own.at.size() == columns;
        untouched[thread] = own.tick == 0 && std::ranges::all_of(own.at, [](std::ptrdiff_t at) { return at == -1; });
    }
    if (team != 4) GTEST_SKIP() << "OpenMP gave the second region " << team << " threads, not 4";
    for (std::size_t thread = 0; thread < 4; ++thread) EXPECT_TRUE(sized[thread]) << "thread " << thread;
    EXPECT_EQ(marks[0].at[7], 5);
    EXPECT_EQ(marks[0].tick, 9);
    for (std::size_t thread = 1; thread < 4; ++thread) EXPECT_TRUE(untouched[thread]) << "thread " << thread;
}
#endif

TEST(AmgProducts, SmoothedProlongationIsTheProductWithACopyOfTheSmootherBitForBit) {
    const Threads threads(4);
    for (const auto& bulk : {test::hex_bar(4), test::shell_sheet(16), test::mixed_assembly(6)}) {
        const auto r = assemble(bulk, false);
        const detail::ScaledAmgMatrix scaled(r.k);
        const detail::AmgHierarchy h(scaled.matrix, r.modes.get(), scaled.scale);
        ASSERT_GT(h.levels.size(), 1u);
        const auto& fine = h.levels.front();
        ASSERT_TRUE(fine.tentative);
        const auto t = fine.tentative->csr();
        const auto expected = smoothed_by_copy(*fine.A, fine.smoother, *t);
        SCOPED_TRACE(std::format("n={}", r.k.n));
        expect_same_bits(*fine.P, *expected);
        threads.set(1);
        const auto on_one_thread = detail::amg_smoothed_product(*fine.A, fine.smoother, *t);
        threads.set(4);
        expect_same_bits(*on_one_thread, *expected);
    }
}

TEST(AmgProducts, GalerkinOperatorInBlocksIsTheTwoProductsBitForBitOnStructures) {
    const Threads threads(4);
    for (const auto& bulk : {test::hex_bar(4), test::shell_sheet(16), test::mixed_assembly(6)}) {
        const auto r = assemble(bulk, false);
        SCOPED_TRACE(std::format("n={}", r.k.n));
        const detail::ScaledAmgMatrix scaled(r.k);
        expect_galerkin_products_match(detail::AmgHierarchy(scaled.matrix, r.modes.get(), scaled.scale), threads);
    }
}

// A coarse row that R leaves empty, or that reads only rows of A P with nothing in them,
// is an empty row of the result. One at the end of a block starts where the block's
// arrays end, and when a whole block is empty the arrays have no element at all: the
// rows must be placed without indexing an element that is not there. Here a fine
// operator of five equations whose last is on its own, coarsened to four with rows 1
// and 3 empty, then with every row empty, at one coarse row to a block and all at once,
// on four threads and on one.
TEST(AmgProducts, GalerkinOperatorKeepsEmptyRowsWhereverTheyFall) {
    const Threads threads(4);
    const auto a = host_csr(5, 5, {{0, 0, 2.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 1, 2.0}, {1, 2, -1.0}, {2, 1, -1.0},
                                   {2, 2, 2.0}, {2, 3, -0.5}, {3, 2, -0.5}, {3, 3, 2.0}, {4, 4, 1.0}});
    const auto p = host_csr(5, 4, {{0, 0, 1.0}, {1, 0, 0.5}, {1, 2, 0.5}, {2, 2, 1.0}, {3, 2, 0.25}});
    const auto some = host_csr(4, 5, {{0, 0, 1.0}, {0, 1, 0.5}, {2, 1, 0.5}, {2, 2, 1.0}, {2, 3, 0.25}});
    // Reads only fine row 4, whose row of A P is empty because P has nothing in row 4.
    const auto none = host_csr(4, 5, {{0, 4, 1.0}, {2, 4, 3.0}});
    for (const AmgHostCsr* r : {&some, &none}) {
        const auto expected = galerkin_by_two_products(a, p, *r);
        ASSERT_EQ(expected->nrows, 4u);
        ASSERT_EQ(expected->ptr[1], expected->ptr[2]);
        ASSERT_EQ(expected->ptr[3], expected->ptr[4]);
        for (const std::size_t block : {std::size_t(1), kAllAtOnce}) {
            SCOPED_TRACE(std::format("{} nonzeros expected, blocks of {}", expected->nnz, block));
            expect_same_bits(*detail::amg_galerkin(a, p, *r, block), *expected);
            threads.set(1);
            const auto on_one_thread = detail::amg_galerkin(a, p, *r, block);
            threads.set(4);
            expect_same_bits(*on_one_thread, *expected);
        }
    }
    ASSERT_GT(galerkin_by_two_products(a, p, some)->nnz, 0u);
    ASSERT_EQ(galerkin_by_two_products(a, p, none)->nnz, 0u);
}

// Scalar aggregation, with edges that span thousands of equations and then with no
// order in the numbering at all: rows of A P are read by coarse rows far apart, so a
// row dropped a block too early, or looked up in the wrong block, changes the result.
TEST(AmgProducts, GalerkinOperatorInBlocksIsTheTwoProductsBitForBitWithoutLocality) {
    const Threads threads(4);
    const auto problem = test::pcg_partition_problem(4096);
    for (const auto& k : {problem.matrix, shuffled(problem.matrix, 7)}) {
        const detail::ScaledAmgMatrix scaled(k);
        expect_galerkin_products_match(detail::AmgHierarchy(scaled.matrix), threads);
    }
}
