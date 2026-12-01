#pragma once
// include/core/host_memory.hpp

#include <cstdint>

namespace vibestran {

/// The machine's physical memory in bytes, or 0 where the platform does not say.
[[nodiscard]] std::uint64_t physical_memory_bytes();

/// Give the system back the heap pages that were freed but are still held. glibc
/// keeps the small blocks a parser frees by the million, and large arrays allocated
/// later are mapped apart from them, so what was freed stays resident and unused:
/// 0.5 GiB after reading a 384 000-element deck whose model takes 0.3 GiB. It takes
/// about 0.3% of a run, so it is for models large enough for memory to matter. Does
/// nothing on other allocators.
void release_freed_memory();

} // namespace vibestran
