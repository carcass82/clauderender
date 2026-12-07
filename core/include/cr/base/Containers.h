#pragma once

// Containers and vocabulary types. They are aliases: the member functions (push_back, size,
// begin, ...) are those of the wrapped type, and a replacement must offer the same ones.

#include "cr/Types.h"

#include <array>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cr
{

template<class T, class Allocator = std::allocator<T>>
using Array = std::vector<T, Allocator>;
template<class T, usize N>
using StaticArray = std::array<T, N>;
template<class K, class V, class Compare = std::less<K>>
using Map = std::map<K, V, Compare>;
template<class K, class V, class Hash = std::hash<K>>
using HashMap = std::unordered_map<K, V, Hash>;
template<class K, class Hash = std::hash<K>>
using HashSet = std::unordered_set<K, Hash>;
template<class A, class B>
using Pair = std::pair<A, B>;
template<class... T>
using Tuple = std::tuple<T...>;
template<class T>
using Optional = std::optional<T>;
template<class Signature>
using Function = std::function<Signature>;
template<class T>
using InitList = std::initializer_list<T>;

template<class... T>
constexpr auto MakeTuple(T&&... inValues)
{
	return std::make_tuple(std::forward<T>(inValues)...);
}

} // namespace cr
