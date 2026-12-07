#pragma once

#include "cr/Types.h"
#include <chrono>

namespace cr
{

using TimePoint = std::chrono::steady_clock::time_point;

inline TimePoint Now()
{
	return std::chrono::steady_clock::now();
}
template<class T = f64>
T SecondsBetween(TimePoint inFrom, TimePoint inTo)
{
	return std::chrono::duration<T>(inTo - inFrom).count();
}
inline f64 ElapsedMs(TimePoint inSince)
{
	return std::chrono::duration<f64, std::milli>(Now() - inSince).count();
}

} // namespace cr
