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
