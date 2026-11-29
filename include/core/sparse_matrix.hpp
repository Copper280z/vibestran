#pragma once
// include/core/sparse_matrix.hpp
// Sparse symmetric matrix stored as a COO (triplet) builder that assembles
// into Compressed Sparse Row (CSR) format via Eigen.
//
// Design rationale for GPU readiness:
//   - The final CSR arrays (row_ptr, col_ind, values) are contiguous vectors
//     that can be transferred directly to device memory for cuSPARSE or
//     Vulkan SSBO usage without reformatting.
//   - Assembly uses addTriplet() which is cache-friendly for parallel element
//     assembly with atomic accumulation on GPU.

#include <cstdint>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace vibestran {

/// A triplet (row, col, value) for sparse matrix assembly
struct Triplet {
  int32_t row;
  int32_t col;
  double value;
};

enum class SymmetryStorage {
  Full,
  Lower,
};

/// Builds a global stiffness matrix by accumulating element contributions.
/// After all elements are assembled, call finalize() to produce the CSR form.
class SparseMatrixBuilder {
public:
  explicit SparseMatrixBuilder(int size) : size_(size) {}

  SparseMatrixBuilder(int size, size_t reserve_triplets) : size_(size) {
    triplets_.reserve(reserve_triplets);
  }

  /// Add a value to position (row, col) — duplicates are summed on finalize
  void add(int row, int col, double value) {
    if (row < first_row_ || row >= last_row_)
      return;
    triplets_.push_back({row, col, value});
  }

  /// Keep only what is added to rows [first, last) from here on, and drop the rest
  /// as it arrives. A model whose triplets would not fit in memory is assembled a
  /// window of rows at a time: each pass keeps one window, build_rows() makes its
  /// rows, and join_rows() makes the matrix of them.
  // cppcheck-suppress unusedFunction -- called from assembly_parallel.hpp
  void keep_rows(int first, int last) noexcept {
    first_row_ = first;
    last_row_ = last;
  }

  /// Add a dense local stiffness block.
  /// global_dofs contains the global equation indices for each local DOF;
  /// CONSTRAINED_DOF entries are skipped automatically.
  /// ke must be (n x n) in row-major order where n = global_dofs.size()
  void add_element_stiffness(std::span<const int32_t> global_dofs,
                             std::span<const double> ke);

  /// Add an element load vector contribution to the global force vector.
  void add_element_force(std::span<const int32_t> global_dofs,
                         std::span<const double> fe, std::vector<double> &F);

  [[nodiscard]] int size() const noexcept { return size_; }

  /// Finalize: sort and deduplicate triplets in-place, then produce CSR data.
  /// Destructive: clears the triplet list to free memory after building.
  /// Returns the CSR data directly for potential GPU upload.
  struct CsrData {
    std::vector<int> row_ptr;   // size = n+1
    std::vector<int> col_ind;   // size = nnz
    std::vector<double> values; // size = nnz
    int n;
    int nnz;
    SymmetryStorage symmetry{SymmetryStorage::Full};

    [[nodiscard]] bool stores_lower_triangle_only() const noexcept {
      return symmetry == SymmetryStorage::Lower;
    }

    /// Multiply by x, interpreting lower-triangular storage as a symmetric
    /// matrix L + L^T - diag(L).
    [[nodiscard]] std::vector<double> multiply(std::span<const double> x) const;

    /// Expand lower-triangular symmetric storage to a full symmetric CSR.
    /// Returns a copy unchanged when this matrix is already full.
    [[nodiscard]] CsrData expanded_symmetric() const;

    /// Extract the lower triangle into symmetric-lower CSR storage.
    /// Returns a copy unchanged when this matrix already stores only the lower
    /// triangle.
    [[nodiscard]] CsrData lower_triangle() const;
  };

  [[nodiscard]] CsrData build_csr();

  /// Consecutive rows of a matrix: row_ptr starts at 0 and counts within the block.
  struct RowBlock {
    int first_row{0};
    std::vector<int> row_ptr;   // size = rows + 1
    std::vector<int> col_ind;
    std::vector<double> values;
    bool has_upper{false};      // an entry right of the diagonal
  };

  /// Rows [first_row, last_row) from this builder's triplets, every one of which
  /// must lie in them (see keep_rows). Sorted, with duplicates summed in insertion
  /// order, exactly as build_csr() would make these rows. Destructive in the same way.
  [[nodiscard]] RowBlock build_rows(int first_row, int last_row);

  /// The matrix of `size` rows that the blocks hold between them, in row order with
  /// none missing. Each block is freed as it is copied, so the peak is the matrix
  /// and one block, not the matrix twice.
  [[nodiscard]] static CsrData join_rows(int size, std::vector<RowBlock> &&blocks);

  /// Reserve storage for approximately this many triplets.
  // cppcheck-suppress unusedFunction -- called by solver assembly setup
  void reserve_triplets(size_t count) { triplets_.reserve(count); }

  /// Take another builder's triplets, after this one's, without copying them.
  void merge_from(SparseMatrixBuilder&& other);

  /// The triplets added since the last merge_from. Only used in tests.
  // cppcheck-suppress unusedFunction -- called from test_sparse_matrix.cpp, which Eigen stops cppcheck on
  [[nodiscard]] const std::vector<Triplet> &triplets() const noexcept {
    return triplets_;
  }

private:
  int size_;
  int first_row_{0};
  int last_row_{std::numeric_limits<int>::max()};
  std::vector<std::vector<Triplet>> merged_;
  std::vector<Triplet> triplets_;
};

} // namespace vibestran
