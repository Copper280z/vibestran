#pragma once
// A vector that leaves new elements unset.
//
// std::vector zeroes what resize() adds, on the calling thread. For an array of a
// gigabyte that the next loop fills from every thread, that is a pass over memory on
// one thread, and the one that first touches every page. Elements here are
// default-initialized, which for an arithmetic type does nothing: the threads that
// fill the array are the first to touch it. Every element must be written before it
// is read.
#include <memory>
#include <utility>
#include <vector>

namespace vibestran::detail {
template<class T> struct UnsetAllocator : std::allocator<T> {
    template<class U> struct rebind { using other = UnsetAllocator<U>; };
    UnsetAllocator() = default;
    // cppcheck-suppress noExplicitConstructor -- an allocator converts from one for another type implicitly, as std::allocator does
    template<class U> explicit(false) UnsetAllocator(const UnsetAllocator<U>&) noexcept {}

    // cppcheck-suppress unusedFunction -- called by std::vector, through std::allocator_traits
    template<class U> void construct(U* at) noexcept(noexcept(::new (static_cast<void*>(at)) U)) {
        ::new (static_cast<void*>(at)) U;
    }
    template<class U, class... Args> void construct(U* at, Args&&... args) {
        ::new (static_cast<void*>(at)) U(std::forward<Args>(args)...);
    }
};

template<class T> using UnsetVector = std::vector<T, UnsetAllocator<T>>;
} // namespace vibestran::detail
