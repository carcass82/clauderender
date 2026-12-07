#pragma once

// Smart pointers, move/swap utilities and raw memory.

#include "cr/Types.h"

#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

namespace cr
{

template<class T>
using SharedPtr = std::shared_ptr<T>;
template<class T>
using UniquePtr = std::unique_ptr<T>;

template<class T, class... A>
SharedPtr<T> MakeShared(A&&... inArgs)
{
	return std::make_shared<T>(std::forward<A>(inArgs)...);
}
template<class T, class... A>
UniquePtr<T> MakeUnique(A&&... inArgs)
{
	return std::make_unique<T>(std::forward<A>(inArgs)...);
}

template<class T>
constexpr std::remove_reference_t<T>&& Move(T&& inValue) noexcept
{
	return static_cast<std::remove_reference_t<T>&&>(inValue);
}
template<class T>
constexpr T&& Forward(std::remove_reference_t<T>& inValue) noexcept
{
	return static_cast<T&&>(inValue);
}
template<class T>
constexpr T&& Forward(std::remove_reference_t<T>&& inValue) noexcept
{
	static_assert(!std::is_lvalue_reference_v<T>);
	return static_cast<T&&>(inValue);
}
template<class T, class U = T>
constexpr T Exchange(T& inoutValue, U&& inNewValue)
{
	return std::exchange(inoutValue, std::forward<U>(inNewValue));
}
template<class T>
constexpr void Swap(T& inoutA, T& inoutB)
{
	std::swap(inoutA, inoutB);
}

template<class T>
inline constexpr bool kIS_VOID = std::is_void_v<T>;

inline void* MemCopy(void* outDestination, const void* inSource, usize inBytes)
{
	return std::memcpy(outDestination, inSource, inBytes);
}
inline int MemCompare(const void* inA, const void* inB, usize inBytes)
{
	return std::memcmp(inA, inB, inBytes);
}

} // namespace cr
