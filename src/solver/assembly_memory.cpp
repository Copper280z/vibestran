// src/solver/assembly_memory.cpp
#include "solver/assembly_memory.hpp"
#include "core/host_memory.hpp"
#include <cstdint>
#include <cstdlib>

namespace vibestran {

// cppcheck-suppress unusedFunction -- called from linear_static.cpp
AssemblyMemory default_assembly_memory() {
  if (const char *text = std::getenv("VIBESTRAN_ASSEMBLY_MEMORY_MIB")) {
    char *end = nullptr;
    const unsigned long long mib = std::strtoull(text, &end, 10);
    if (end != text && *end == '\0' && mib > 0 && mib < (1ull << 40))
      return {static_cast<std::size_t>(mib) << 20, static_cast<std::size_t>(mib) << 20};
  }
  const std::uint64_t physical = physical_memory_bytes();
  if (physical == 0)
    return {};
  return {static_cast<std::size_t>(physical / 4), static_cast<std::size_t>(physical / 8)};
}

} // namespace vibestran
