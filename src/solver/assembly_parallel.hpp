#pragma once

#include "core/mpc_handler.hpp"
#include "core/model.hpp"
#include "core/release_storage.hpp"
#include "core/sparse_matrix.hpp"
#include "elements/element_base.hpp"
#include "elements/element_factory.hpp"
#include "solver/assembly_memory.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <algorithm>
#include <vector>

#ifdef HAVE_TBB
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#endif

namespace vibestran::detail {

inline int element_num_dofs(ElementType type) {
  switch (type) {
  case ElementType::CQUAD4:
    return 24;
  case ElementType::CTRIA3:
    return 18;
  case ElementType::CHEXA8:
    return 24;
  case ElementType::CHEXA20:
    return 60;
  case ElementType::CTETRA4:
    return 12;
  case ElementType::CTETRA10:
    return 30;
  case ElementType::CPENTA6:
    return 18;
  case ElementType::CPENTA15:
    return 45;
  case ElementType::CBAR:
  case ElementType::CBEAM:
  case ElementType::CROD:
  case ElementType::CONROD:
  case ElementType::CBUSH:
    return 12;
  case ElementType::CELAS1:
  case ElementType::CELAS2:
  case ElementType::CMASS1:
  case ElementType::CMASS2:
    return 2;
  case ElementType::CONM2:
    return 6;
  case ElementType::CHBDY:
    return 0;
  }
  return 0;
}

// Triplets for one triangle of each element in [first, last). Constraints can add
// more, so a builder may still grow past this.
inline size_t triplet_capacity(const Model& model, size_t first, size_t last) {
  size_t total = 0;
  for (size_t i = first; i < last; ++i) {
    const auto ndof = static_cast<size_t>(element_num_dofs(model.elements[i].type));
    total += ndof * (ndof + 1) / 2;
  }
  return total;
}

inline std::vector<double> to_row_major(const LocalKe& matrix) {
  const int rows = static_cast<int>(matrix.rows());
  const int cols = static_cast<int>(matrix.cols());
  std::vector<double> values(static_cast<size_t>(rows * cols));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      values[static_cast<size_t>(r * cols + c)] = matrix(r, c);
  return values;
}

// Contiguous chunks of elements. Merging what each chunk produced in chunk order
// gives element order whatever the thread count or scheduling, so sums and lists
// built from it are bitwise reproducible.
inline constexpr size_t kElementsPerChunk = 512;

inline size_t element_chunk_count(size_t n_elems) {
  return (n_elems + kElementsPerChunk - 1) / kElementsPerChunk;
}

/// body(chunk, first element, one past the last) for each chunk of n_elems.
template <typename Body>
inline void for_element_chunks(size_t n_elems, Body&& body) {
  const size_t n_chunks = element_chunk_count(n_elems);
  const auto one = [&](size_t c) {
    body(c, c * kElementsPerChunk, std::min(n_elems, (c + 1) * kElementsPerChunk));
  };
#ifdef HAVE_TBB
  tbb::parallel_for(tbb::blocked_range<size_t>(0, n_chunks, 1),
                    [&](const tbb::blocked_range<size_t>& range) {
                      for (size_t c = range.begin(); c != range.end(); ++c)
                        one(c);
                    });
#else
  for (size_t c = 0; c < n_chunks; ++c)
    one(c);
#endif
}

template <typename MatrixFn>
inline void assemble_element_matrix(const Model& model,
                                    const MpcHandler& mpc_handler,
                                    SparseMatrixBuilder& builder,
                                    MatrixFn&& matrix_fn) {
  const DofMap& dof_map = mpc_handler.full_dof_map();

#ifdef HAVE_TBB
  // Each chunk into its own builder: the triplets then arrive in element order,
  // so duplicate entries are summed in the same order every run and K is bitwise
  // reproducible (with thread-local builders it varied in the last bits between
  // runs, which moved the solution of an ill-conditioned model by ~cond(K) eps).
  const size_t n_elems = model.elements.size();
  const size_t n_chunks = element_chunk_count(n_elems);
  std::vector<SparseMatrixBuilder> chunk_builders;
  chunk_builders.reserve(n_chunks);
  for (size_t c = 0; c < n_chunks; ++c)
    chunk_builders.emplace_back(builder.size(), 0);

  for_element_chunks(n_elems, [&](size_t c, size_t first, size_t last) {
    auto& chunk_builder = chunk_builders[c];
    chunk_builder.reserve_triplets(triplet_capacity(model, first, last));
    for (size_t i = first; i < last; ++i) {
      const auto& elem_data = model.elements[i];
      auto elem = make_element(elem_data, model);
      auto gdofs = elem->global_dof_indices(dof_map);
      LocalKe matrix = matrix_fn(*elem);
      auto matrix_row_major = to_row_major(matrix);
      mpc_handler.apply_to_stiffness(gdofs, matrix_row_major, chunk_builder);
    }
  });

  for (auto& chunk_builder : chunk_builders)
    builder.merge_from(std::move(chunk_builder));
#else
  builder.reserve_triplets(triplet_capacity(model, 0, model.elements.size()));
  for (const auto& elem_data : model.elements) {
    auto elem = make_element(elem_data, model);
    auto gdofs = elem->global_dof_indices(dof_map);
    LocalKe matrix = matrix_fn(*elem);
    auto matrix_row_major = to_row_major(matrix);
    mpc_handler.apply_to_stiffness(gdofs, matrix_row_major, builder);
  }
#endif
}

// Each triplet is held twice: as it was added, and in the copy sorted by row.
inline constexpr size_t kBytesPerTriplet = 2 * sizeof(Triplet);

struct AssembledCsr {
  SparseMatrixBuilder::CsrData csr;
  double element_ms{0}; ///< forming the element matrices and their triplets
  double csr_ms{0};     ///< sorting and summing the triplets into rows
  size_t windows{1};    ///< passes over the elements, each for a window of rows
};

/// The matrix assemble_element_matrix() and build_csr() make of the elements, held
/// to `memory` on the way. A model within memory.one_pass_bytes takes exactly that
/// path, with what its constraints add to its elements counted. A larger one is
/// assembled a window of rows at a time: a first pass finds the rows each element
/// reaches and bounds the triplets of each row, which fixes the windows; then each
/// window has its own pass over the elements that reach it, keeping only its rows'
/// triplets. A row's triplets arrive in element order in both cases, so the two
/// matrices are equal bit for bit. An element's matrix is formed once for each window
/// that holds one of its rows: little more than once on a mesh numbered with any
/// locality when a window is far more rows than an element spans, and at most once
/// for each of its equations. An element with no row at all is still formed once, so
/// that matrix_fn rejects the same elements whichever way the model is assembled.
template <typename MatrixFn>
inline AssembledCsr assemble_element_csr(const Model& model,
                                         const MpcHandler& mpc_handler,
                                         int size,
                                         MatrixFn&& matrix_fn,
                                         const AssemblyMemory& memory = default_assembly_memory()) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
  };
  const size_t n_elems = model.elements.size();
  AssembledCsr out;
  const auto start = Clock::now();

  // The lowest and highest row of each element, and for each row at most how many
  // triplets it gets: with no zero in an element's matrix, its k-th lowest equation
  // gets k lower-triangle entries, and equal equations get both (i, j) and (j, i).
  const DofMap& dof_map = mpc_handler.full_dof_map();
  std::vector<EqIndex> lowest, highest;
  std::vector<int> row_triplets;
  const auto find_rows = [&] {
    lowest.resize(n_elems);
    highest.resize(n_elems);
    row_triplets.assign(static_cast<size_t>(size), 0);
    for_element_chunks(n_elems, [&](size_t, size_t first, size_t last) {
      std::vector<EqIndex> rows;
      for (size_t i = first; i < last; ++i) {
        const auto elem = make_element(model.elements[i], model);
        mpc_handler.reduced_equations(elem->global_dof_indices(dof_map), rows);
        std::ranges::sort(rows);
        lowest[i] = rows.empty() ? 0 : rows.front();
        highest[i] = rows.empty() ? -1 : rows.back();
        for (size_t k = 0; k < rows.size(); ++k) {
          size_t upto = k + 1;
          while (upto < rows.size() && rows[upto] == rows[k])
            ++upto;
          std::atomic_ref<int>(row_triplets[static_cast<size_t>(rows[k])])
              .fetch_add(static_cast<int>(upto), std::memory_order_relaxed);
        }
      }
    });
  };

  // One pass when the triplets of the elements' own DOFs fit, which is what its
  // builders reserve. Constraints can make far more of an element than that: one that
  // holds a dependent DOF gets a row for every equation the DOF depends on and a full
  // block between them, so a spring on the reference grid of an RBE3 over a hundred
  // grids reaches three hundred equations. With constraints the rows are therefore
  // counted before one pass is chosen, which costs a pass over the elements that
  // forms no matrix.
  const size_t one_pass_triplets = memory.one_pass_bytes / kBytesPerTriplet;
  bool one_pass = triplet_capacity(model, 0, n_elems) <= one_pass_triplets;
  bool rows_found = false;
  if (one_pass && mpc_handler.has_constraints()) {
    find_rows();
    rows_found = true;
    one_pass = std::accumulate(row_triplets.begin(), row_triplets.end(), size_t(0)) <= one_pass_triplets;
  }
  if (one_pass) {
    SparseMatrixBuilder builder(size);
    assemble_element_matrix(model, mpc_handler, builder, matrix_fn);
    const auto assembled = Clock::now();
    out.csr = builder.build_csr();
    out.element_ms = ms(start, assembled);
    out.csr_ms = ms(assembled, Clock::now());
    return out;
  }
  if (!rows_found)
    find_rows();

  const size_t per_window = std::max<size_t>(memory.window_bytes / kBytesPerTriplet, 1);
  std::vector<int> first_row{0};
  size_t held = 0;
  for (int row = 0; row < size; ++row) {
    const auto count = static_cast<size_t>(row_triplets[static_cast<size_t>(row)]);
    if (held != 0 && held + count > per_window) {
      first_row.push_back(row);
      held = 0;
    }
    held += count;
  }
  first_row.push_back(size);
  release_storage(row_triplets);

  const size_t n_chunks = element_chunk_count(n_elems);
  std::vector<SparseMatrixBuilder::RowBlock> blocks;
  blocks.reserve(first_row.size() - 1);
  auto mark = Clock::now();
  out.element_ms = ms(start, mark);
  for (size_t w = 0; w + 1 < first_row.size(); ++w) {
    const int lo = first_row[w], hi = first_row[w + 1];
    // A builder for each chunk, merged in chunk order, as in one pass.
    std::vector<SparseMatrixBuilder> chunk_builders;
    chunk_builders.reserve(n_chunks);
    for (size_t c = 0; c < n_chunks; ++c)
      chunk_builders.emplace_back(size).keep_rows(lo, hi);
    for_element_chunks(n_elems, [&](size_t c, size_t first, size_t last) {
      auto& chunk_builder = chunk_builders[c];
      std::vector<EqIndex> rows;
      bool reserved = false;
      for (size_t i = first; i < last; ++i) {
        if (highest[i] < lowest[i]) {
          // Every DOF constrained, so no row in any window. One pass forms the matrix
          // of such an element all the same, and so reports one that has none (an
          // inverted solid, a missing property): the first window does too, or the
          // same deck would fail or run according to how much memory there is.
          if (w == 0)
            (void)matrix_fn(*make_element(model.elements[i], model));
          continue;
        }
        if (highest[i] < lo || lowest[i] >= hi)
          continue;
        // Between its lowest and highest rows an element reaches few: its matrix is
        // formed only for a window that holds one of them.
        const auto elem = make_element(model.elements[i], model);
        const auto gdofs = elem->global_dof_indices(dof_map);
        mpc_handler.reduced_equations(gdofs, rows);
        if (std::ranges::none_of(rows, [lo, hi](EqIndex row) { return row >= lo && row < hi; }))
          continue;
        // All the chunk could hold, as in one pass: pages it does not fill are never
        // touched, and a builder left to grow leaves freed blocks the allocator keeps.
        if (!std::exchange(reserved, true))
          chunk_builder.reserve_triplets(triplet_capacity(model, first, last));
        const LocalKe matrix = matrix_fn(*elem);
        const auto matrix_row_major = to_row_major(matrix);
        mpc_handler.apply_to_stiffness(gdofs, matrix_row_major, chunk_builder);
      }
    });
    SparseMatrixBuilder window(size);
    window.keep_rows(lo, hi);
    for (auto& chunk_builder : chunk_builders)
      window.merge_from(std::move(chunk_builder));
    const auto assembled = Clock::now();
    out.element_ms += ms(mark, assembled);
    blocks.push_back(window.build_rows(lo, hi));
    mark = Clock::now();
    out.csr_ms += ms(assembled, mark);
  }
  out.windows = first_row.size() - 1;
  out.csr = SparseMatrixBuilder::join_rows(size, std::move(blocks));
  out.csr_ms += ms(mark, Clock::now());
  return out;
}

} // namespace vibestran::detail
