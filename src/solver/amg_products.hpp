#pragma once
// The two sparse products of a smoothed-aggregation setup, formed without the
// intermediates that made the setup the largest moment of a solve.
//
// Both give the values AMGCL's row-by-row product (spgemm_saad) gives, bit for bit:
// every entry is accumulated from the same terms in the same order. AMGCL uses that
// product up to 16 threads and another, which sums in a different order, above; these
// do not depend on the thread count.
#define AMGCL_NO_BOOST
#include <amgcl/backend/builtin.hpp>
#include <amgcl/detail/sort_row.hpp>
#include "core/exceptions.hpp"
#include "core/release_storage.hpp"
#include "unset_vector.hpp"
#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace vibestran::detail {
using AmgHostCsr = amgcl::backend::builtin<double, int, int>::matrix;

// One per thread: for each column, the tick at which a row of a product last wrote
// it. A row takes the ticks from its first on, one per entry, so a column written
// before the row began has a lower tick than the row's first, and one written by the
// row is its entry at the difference. Ticks only grow, through every pass of a call
// the thread takes part in.
struct AmgProductMarks {
    std::vector<std::ptrdiff_t> at;
    std::ptrdiff_t tick{0};

    void resize(std::size_t columns) {
        at.assign(columns, -1);
        tick = 0;
    }
};

inline std::vector<AmgProductMarks> amg_product_marks() {
#ifdef _OPENMP
    return std::vector<AmgProductMarks>(std::size_t(omp_get_max_threads()));
#else
    return std::vector<AmgProductMarks>(1);
#endif
}

// The calling thread's marks for products of `columns` columns, made ready the first
// time the thread asks. A product is several parallel regions, and OpenMP may give a
// later one a larger team than an earlier one had, so a thread cannot rely on having
// been in the region before: each region asks, and a thread that is new starts with no
// column written.
inline AmgProductMarks& amg_own_marks(std::vector<AmgProductMarks>& marks, std::size_t columns) {
#ifdef _OPENMP
    AmgProductMarks& own = marks[std::size_t(omp_get_thread_num())];
#else
    AmgProductMarks& own = marks.front();
#endif
    if (own.at.size() != columns) own.resize(columns);
    return own;
}

inline int amg_nonzero_count(std::size_t nonzeros, const char* what) {
    if (nonzeros > std::size_t(std::numeric_limits<int>::max()))
        throw SolverError(std::format("AMG setup: {} would have {} nonzeros, more than the {} a level can index",
            what, nonzeros, std::numeric_limits<int>::max()));
    return int(nonzeros);
}

// P = (I - M A) T with sorted rows, M the diagonal `weights`: the product of a copy of
// A holding I - M A with T, without the copy.
inline std::shared_ptr<AmgHostCsr> amg_smoothed_product(const AmgHostCsr& a, const std::vector<double>& weights,
                                                        const AmgHostCsr& t) {
    const auto n = std::ptrdiff_t(a.nrows);
    auto p = std::make_shared<AmgHostCsr>();
    p->set_size(a.nrows, t.ncols);
    p->ptr[0] = 0;
    auto marks = amg_product_marks();
    std::vector<std::size_t> length(a.nrows);
#pragma omp parallel
    {
        auto& mark = amg_own_marks(marks, t.ncols);
        std::ptrdiff_t* at = mark.at.data();
        std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            const std::ptrdiff_t row = tick++;
            std::size_t count = 0;
            for (int ja = a.ptr[i]; ja < a.ptr[i + 1]; ++ja) {
                const int ca = a.col[ja];
                for (int jb = t.ptr[ca]; jb < t.ptr[ca + 1]; ++jb) {
                    const int cb = t.col[jb];
                    if (at[cb] < row) { at[cb] = row; ++count; }
                }
            }
            length[std::size_t(i)] = count;
        }
        mark.tick = tick;
    }
    const int total = amg_nonzero_count(std::accumulate(length.begin(), length.end(), std::size_t(0)), "a prolongation");
    for (std::ptrdiff_t i = 0; i < n; ++i) p->ptr[i + 1] = p->ptr[i] + int(length[std::size_t(i)]);
    p->set_nonzeros(std::size_t(total));
#pragma omp parallel
    {
        auto& mark = amg_own_marks(marks, t.ncols);
        std::ptrdiff_t* at = mark.at.data();
        std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            const std::ptrdiff_t row = tick;
            int* col = p->col + p->ptr[i];
            double* val = p->val + p->ptr[i];
            int end = 0;
            const double weight = weights[std::size_t(i)];
            for (int ja = a.ptr[i]; ja < a.ptr[i + 1]; ++ja) {
                const int ca = a.col[ja];
                const double va = (ca == i ? 1.0 : 0.0) - weight * a.val[ja];
                for (int jb = t.ptr[ca]; jb < t.ptr[ca + 1]; ++jb) {
                    const int cb = t.col[jb];
                    const double vb = t.val[jb];
                    if (at[cb] < row) {
                        at[cb] = row + end;
                        col[end] = cb;
                        val[end] = va * vb;
                        ++end;
                    } else {
                        val[at[cb] - row] += va * vb;
                    }
                }
            }
            tick = row + end + 1;
            amgcl::detail::sort_row(col, val, end);
        }
        mark.tick = tick;
    }
    return p;
}

// Nonzeros of A whose rows of A P are formed together by amg_galerkin. A matrix with
// no more than this is done at once.
inline constexpr std::size_t kAmgGalerkinBlock = std::size_t(1) << 23;

// R (A P) with sorted rows.
//
// All of A P is several times the size of the result on a 3D solid, and it is only an
// intermediate. Row k of A P is read by the coarse rows from the first to the last that
// R couples to k, so it is formed when the first is reached and dropped after the
// last: coarse rows are taken a block at a time, the rows of A P a block is the first
// to read are formed together, and they are freed together once no later block reads
// one. Each row of A P is still formed once. A numbering in which coarse rows near in
// number read fine rows near in number, as a mesh's usually is, keeps only a few
// blocks' rows at a time; one with no such order keeps them all, as before.
inline std::shared_ptr<AmgHostCsr> amg_galerkin(const AmgHostCsr& a, const AmgHostCsr& p, const AmgHostCsr& r,
                                                std::size_t block_nonzeros = kAmgGalerkinBlock) {
    const auto n = std::ptrdiff_t(a.nrows), nc = std::ptrdiff_t(r.nrows);
    const auto columns = p.ncols;

    // The first and last coarse row to read each row of A P.
    std::vector<int> first(a.nrows, -1), last(a.nrows, -1);
    for (std::ptrdiff_t i = 0; i < nc; ++i)
        for (int j = r.ptr[i]; j < r.ptr[i + 1]; ++j) {
            const int k = r.col[j];
            if (first[std::size_t(k)] < 0) first[std::size_t(k)] = int(i);
            last[std::size_t(k)] = int(i);
        }
    // Fine rows by the coarse row that reads them first.
    std::vector<int> born_start(r.nrows + 1, 0);
    for (std::ptrdiff_t k = 0; k < n; ++k)
        if (first[std::size_t(k)] >= 0) ++born_start[std::size_t(first[std::size_t(k)]) + 1];
    std::partial_sum(born_start.begin(), born_start.end(), born_start.begin());
    std::vector<int> born(std::size_t(born_start.back()));
    {
        std::vector<int> next(born_start.begin(), born_start.end() - 1);
        for (std::ptrdiff_t k = 0; k < n; ++k)
            if (first[std::size_t(k)] >= 0) born[std::size_t(next[std::size_t(first[std::size_t(k)])]++)] = int(k);
    }
    release_storage(first);

    // Rows of A P formed together, in the order of `born`. One that is done hands its
    // memory to the next.
    struct Chunk {
        std::vector<std::size_t> ptr;
        UnsetVector<int> col;
        UnsetVector<double> val;
        int last{-1};
    };
    // A block's rows of the result, in arrays the result can take as they are.
    struct Rows {
        std::unique_ptr<int[]> ptr, col;
        std::unique_ptr<double[]> val;
        std::ptrdiff_t height{0};
        int entries{0};
    };
    std::vector<std::unique_ptr<Chunk>> chunks, spare;
    std::vector<Rows> blocks;
    std::vector<int> chunk_of(a.nrows, -1), slot_of(a.nrows, -1);
    auto marks = amg_product_marks();

    for (std::ptrdiff_t b0 = 0; b0 < nc;) {
        std::ptrdiff_t b1 = b0;
        for (std::size_t held = 0; b1 < nc && (b1 == b0 || held < block_nonzeros); ++b1)
            for (int t = born_start[std::size_t(b1)]; t < born_start[std::size_t(b1) + 1]; ++t)
                held += std::size_t(a.ptr[born[std::size_t(t)] + 1] - a.ptr[born[std::size_t(t)]]);

        // The rows of A P this block is the first to read.
        const int* rows = born.data() + born_start[std::size_t(b0)];
        const auto count = std::ptrdiff_t(born_start[std::size_t(b1)] - born_start[std::size_t(b0)]);
        auto chunk = spare.empty() ? std::make_unique<Chunk>() : std::move(spare.back());
        if (!spare.empty()) spare.pop_back();
        chunk->last = -1;
        chunk->ptr.assign(std::size_t(count) + 1, 0);
#pragma omp parallel
        {
            auto& mark = amg_own_marks(marks, columns);
            std::ptrdiff_t* at = mark.at.data();
            std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
            for (std::ptrdiff_t t = 0; t < count; ++t) {
                const std::ptrdiff_t k = rows[t];
                const std::ptrdiff_t row = tick++;
                std::size_t entries = 0;
                for (int ja = a.ptr[k]; ja < a.ptr[k + 1]; ++ja) {
                    const int ca = a.col[ja];
                    for (int jb = p.ptr[ca]; jb < p.ptr[ca + 1]; ++jb) {
                        const int cb = p.col[jb];
                        if (at[cb] < row) { at[cb] = row; ++entries; }
                    }
                }
                chunk->ptr[std::size_t(t) + 1] = entries;
            }
            mark.tick = tick;
        }
        std::partial_sum(chunk->ptr.begin(), chunk->ptr.end(), chunk->ptr.begin());
        // Emptied first, so that growing copies nothing.
        chunk->col.clear();
        chunk->val.clear();
        chunk->col.resize(chunk->ptr.back());
        chunk->val.resize(chunk->ptr.back());
        for (std::ptrdiff_t t = 0; t < count; ++t) {
            chunk_of[std::size_t(rows[t])] = int(chunks.size());
            slot_of[std::size_t(rows[t])] = int(t);
            chunk->last = std::max(chunk->last, last[std::size_t(rows[t])]);
        }
#pragma omp parallel
        {
            auto& mark = amg_own_marks(marks, columns);
            std::ptrdiff_t* at = mark.at.data();
            std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
            for (std::ptrdiff_t t = 0; t < count; ++t) {
                const std::ptrdiff_t k = rows[t];
                const std::ptrdiff_t row = tick;
                int* col = chunk->col.data() + chunk->ptr[std::size_t(t)];
                double* val = chunk->val.data() + chunk->ptr[std::size_t(t)];
                int end = 0;
                for (int ja = a.ptr[k]; ja < a.ptr[k + 1]; ++ja) {
                    const int ca = a.col[ja];
                    const double va = a.val[ja];
                    for (int jb = p.ptr[ca]; jb < p.ptr[ca + 1]; ++jb) {
                        const int cb = p.col[jb];
                        const double vb = p.val[jb];
                        if (at[cb] < row) {
                            at[cb] = row + end;
                            col[end] = cb;
                            val[end] = va * vb;
                            ++end;
                        } else {
                            val[at[cb] - row] += va * vb;
                        }
                    }
                }
                tick = row + end + 1;
            }
            mark.tick = tick;
        }
        chunks.push_back(std::move(chunk));

        // The block's rows of R (A P).
        Rows out;
        out.height = b1 - b0;
        out.ptr = std::make_unique_for_overwrite<int[]>(std::size_t(out.height) + 1);
        std::vector<std::size_t> length(std::size_t(out.height), 0);
#pragma omp parallel
        {
            auto& mark = amg_own_marks(marks, columns);
            std::ptrdiff_t* at = mark.at.data();
            std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = b0; i < b1; ++i) {
                const std::ptrdiff_t row = tick++;
                std::size_t entries = 0;
                for (int jr = r.ptr[i]; jr < r.ptr[i + 1]; ++jr) {
                    const auto k = std::size_t(r.col[jr]);
                    const Chunk& from = *chunks[std::size_t(chunk_of[k])];
                    const int* col = from.col.data();
                    const auto s = std::size_t(slot_of[k]);
                    for (std::size_t e = from.ptr[s]; e < from.ptr[s + 1]; ++e) {
                        const int cb = col[e];
                        if (at[cb] < row) { at[cb] = row; ++entries; }
                    }
                }
                length[std::size_t(i - b0)] = entries;
            }
            mark.tick = tick;
        }
        out.entries = amg_nonzero_count(std::accumulate(length.begin(), length.end(), std::size_t(0)), "a coarse operator");
        out.ptr[0] = 0;
        for (std::ptrdiff_t i = 0; i < out.height; ++i) out.ptr[i + 1] = out.ptr[i] + int(length[std::size_t(i)]);
        out.col = std::make_unique_for_overwrite<int[]>(std::size_t(out.entries));
        out.val = std::make_unique_for_overwrite<double[]>(std::size_t(out.entries));
        // Plain pointers for the rows to offset: a row with no entry at the end of the
        // block starts where the arrays end, which is an address that may be formed
        // and not an element that may be indexed.
        const int* const out_ptr = out.ptr.get();
        int* const out_col = out.col.get();
        double* const out_val = out.val.get();
#pragma omp parallel
        {
            auto& mark = amg_own_marks(marks, columns);
            std::ptrdiff_t* at = mark.at.data();
            std::ptrdiff_t tick = mark.tick;
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = b0; i < b1; ++i) {
                const std::ptrdiff_t row = tick;
                int* col = out_col + out_ptr[i - b0];
                double* val = out_val + out_ptr[i - b0];
                int end = 0;
                for (int jr = r.ptr[i]; jr < r.ptr[i + 1]; ++jr) {
                    const auto k = std::size_t(r.col[jr]);
                    const double va = r.val[jr];
                    const Chunk& from = *chunks[std::size_t(chunk_of[k])];
                    const int* from_col = from.col.data();
                    const double* from_val = from.val.data();
                    const auto s = std::size_t(slot_of[k]);
                    for (std::size_t e = from.ptr[s]; e < from.ptr[s + 1]; ++e) {
                        const int cb = from_col[e];
                        const double vb = from_val[e];
                        if (at[cb] < row) {
                            at[cb] = row + end;
                            col[end] = cb;
                            val[end] = va * vb;
                            ++end;
                        } else {
                            val[at[cb] - row] += va * vb;
                        }
                    }
                }
                tick = row + end + 1;
                amgcl::detail::sort_row(col, val, end);
            }
            mark.tick = tick;
        }
        blocks.push_back(std::move(out));
        for (auto& held : chunks)
            if (held && held->last < b1) spare.push_back(std::move(held));
        b0 = b1;
    }
    chunks.clear();
    spare.clear();

    auto c = std::make_shared<AmgHostCsr>();
    if (blocks.size() == 1) {
        // The whole result: taken as it is.
        Rows& all = blocks.front();
        c->nrows = r.nrows;
        c->ncols = columns;
        c->nnz = std::size_t(all.entries);
        c->ptr = all.ptr.release();
        c->col = all.col.release();
        c->val = all.val.release();
        return c;
    }
    const std::size_t nonzeros = std::accumulate(blocks.begin(), blocks.end(), std::size_t(0),
        [](std::size_t sum, const Rows& block) { return sum + std::size_t(block.entries); });
    c->set_size(r.nrows, columns);
    c->set_nonzeros(std::size_t(amg_nonzero_count(nonzeros, "a coarse operator")));
    c->ptr[0] = 0;
    std::ptrdiff_t row = 0;
    for (auto& block : blocks) {
        const int offset = c->ptr[row];
        const auto height = block.height;
        const auto entries = std::ptrdiff_t(block.entries);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < height; ++i) c->ptr[row + i + 1] = offset + block.ptr[i + 1];
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t e = 0; e < entries; ++e) {
            c->col[offset + e] = block.col[e];
            c->val[offset + e] = block.val[e];
        }
        row += height;
        block = Rows{};
    }
    return c;
}
} // namespace vibestran::detail
