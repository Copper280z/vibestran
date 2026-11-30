#pragma once
// include/core/release_storage.hpp

namespace vibestran {

/// Empties a container and gives its storage back. Assigning `{}` to a vector, like
/// clear(), empties it and keeps the allocation, so it does not lower a peak.
template <typename Container>
void release_storage(Container& container) noexcept {
  Container().swap(container);
}

} // namespace vibestran
