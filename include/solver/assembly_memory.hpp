#pragma once
// include/solver/assembly_memory.hpp

#include <cstddef>
#include <limits>

namespace vibestran {

/// What element triplets may take of memory on their way to a CSR matrix. A triplet
/// is 16 bytes and a matrix entry 12, but a solid's matrix has several triplets to
/// each of its entries (2.6 on a CTETRA10 mesh), and sorting them takes a second
/// copy: all at once, the triplets of a large model need several times the memory of
/// the matrix they make. Either way the matrix is the same, bit for bit.
struct AssemblyMemory {
  /// The matrix is assembled in one pass when its triplets and their sorted copy
  /// fit in this many bytes.
  std::size_t one_pass_bytes{std::numeric_limits<std::size_t>::max()};
  /// Otherwise a window of rows at a time, each window's triplets within this.
  std::size_t window_bytes{std::numeric_limits<std::size_t>::max()};
};

/// A quarter of physical memory in one pass, and otherwise windows of an eighth;
/// one pass always where the platform does not say how much memory there is.
/// VIBESTRAN_ASSEMBLY_MEMORY_MIB sets both limits to its value in MiB, and an
/// invalid value leaves the defaults.
[[nodiscard]] AssemblyMemory default_assembly_memory();

} // namespace vibestran
