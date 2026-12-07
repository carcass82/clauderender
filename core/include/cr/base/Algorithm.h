#pragma once

#include <algorithm>
#include <iterator>
#include <utility>

namespace cr
{

template<class... A>
void Sort(A&&... inArgs)
{
	std::sort(std::forward<A>(inArgs)...);
}
template<class... A>
void StableSort(A&&... inArgs)
{
	std::stable_sort(std::forward<A>(inArgs)...);
}
template<class... A>
auto Partition(A&&... inArgs)
{
	return std::partition(std::forward<A>(inArgs)...);
}
template<class It, class T>
It Find(It inFirst, It inLast, const T& inValue)
{
	return std::find(inFirst, inLast, inValue);
}
template<class It, class Predicate>
bool AnyOf(It inFirst, It inLast, Predicate inPredicate)
{
	return std::any_of(inFirst, inLast, inPredicate);
}
template<class It, class Predicate>
bool NoneOf(It inFirst, It inLast, Predicate inPredicate)
{
	return std::none_of(inFirst, inLast, inPredicate);
}
template<class... A>
auto Transform(A&&... inArgs)
{
	return std::transform(std::forward<A>(inArgs)...);
}
// Number of elements of a C array or container.
template<class T>
constexpr auto Size(const T& inValue)
{
	return std::size(inValue);
}

} // namespace cr
