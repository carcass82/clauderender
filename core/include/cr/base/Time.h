#pragma once

#include <chrono>

namespace cr
{

using TimePoint = std::chrono::steady_clock::time_point;

inline TimePoint Now()
{
	return std::chrono::steady_clock::now();
}
template<class T = double>
T SecondsBetween(TimePoint inFrom, TimePoint inTo)
{
	return std::chrono::duration<T>(inTo - inFrom).count();
}
inline double ElapsedMs(TimePoint inSince)
{
	return std::chrono::duration<double, std::milli>(Now() - inSince).count();
}

} // namespace cr
