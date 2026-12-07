#pragma once

// Scalar and vector math, usable on the CPU and in CUDA device code. The functions forward without
// fixing the argument types, so overload resolution is that of the wrapped function.

#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/MathTypes.h"

#include <glm/common.hpp>
#include <glm/exponential.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace cr
{

// The digits are glm's, so the rounded floats are identical (nvcc cannot evaluate glm::pi at compile time).
inline constexpr float kPI = float(3.14159265358979323846264338327950288);
inline constexpr float kTWO_PI = float(6.28318530717958647692528676655900576);
inline constexpr float kONE_OVER_PI = float(0.318309886183790671537767526745028724);
inline constexpr float kONE_OVER_TWO_PI = float(0.159154943091895335768883763372514362);

template<class T>
CR_HD constexpr T Infinity()
{
	return std::numeric_limits<T>::infinity();
}
template<class T>
CR_HD constexpr T MaxValue()
{
	return (std::numeric_limits<T>::max)();
}
template<class T>
CR_HD constexpr T Lowest()
{
	return std::numeric_limits<T>::lowest();
}

// --- min / max / clamp ----------------------------------------------------------------------------
// (std::min) is parenthesised so that the min/max macros of <windows.h> cannot break it.

template<class T>
CR_HD constexpr T Min(const T& inA, const T& inB)
{
	return (std::min) (inA, inB);
}
template<class T>
CR_HD constexpr T Max(const T& inA, const T& inB)
{
	return (std::max) (inA, inB);
}
template<class T>
constexpr T Min(std::initializer_list<T> inValues)
{
	return (std::min) (inValues);
}
template<class T>
constexpr T Max(std::initializer_list<T> inValues)
{
	return (std::max) (inValues);
}
template<class T>
CR_HD constexpr T Clamp(const T& inValue, const T& inLow, const T& inHigh)
{
	return std::clamp(inValue, inLow, inHigh);
}

// Component-wise versions for vectors.
template<glm::length_t L, class T, glm::qualifier Q>
CR_HD glm::vec<L, T, Q> Min(const glm::vec<L, T, Q>& inA, const glm::vec<L, T, Q>& inB)
{
	return glm::min(inA, inB);
}
template<glm::length_t L, class T, glm::qualifier Q>
CR_HD glm::vec<L, T, Q> Max(const glm::vec<L, T, Q>& inA, const glm::vec<L, T, Q>& inB)
{
	return glm::max(inA, inB);
}
template<glm::length_t L, class T, glm::qualifier Q>
CR_HD glm::vec<L, T, Q> Clamp(const glm::vec<L, T, Q>& inValue, T inLow, T inHigh)
{
	return glm::clamp(inValue, inLow, inHigh);
}

// --- scalar functions -----------------------------------------------------------------------------

// Min/Max return the first argument when the other is NaN; FMin/FMax return the non-NaN one.
template<class A, class B>
CR_HD auto FMin(A inA, B inB)
{
	return std::fmin(inA, inB);
}
template<class A, class B>
CR_HD auto FMax(A inA, B inB)
{
	return std::fmax(inA, inB);
}
template<class A, class B>
CR_HD auto FMod(A inA, B inB)
{
	return std::fmod(inA, inB);
}
template<class A, class B>
CR_HD auto Pow(A inBase, B inExponent)
{
	return std::pow(inBase, inExponent);
}
template<glm::length_t L, class T, glm::qualifier Q>
CR_HD glm::vec<L, T, Q> Pow(const glm::vec<L, T, Q>& inBase, const glm::vec<L, T, Q>& inExponent)
{
	return glm::pow(inBase, inExponent);
}
template<class A, class B>
CR_HD auto Atan2(A inY, B inX)
{
	return std::atan2(inY, inX);
}
template<class T>
CR_HD auto LdExp(T inValue, int inExponent)
{
	return std::ldexp(inValue, inExponent);
}
template<class T>
CR_HD auto FrExp(T inValue, int* outExponent)
{
	return std::frexp(inValue, outExponent);
}
template<class T>
CR_HD auto Abs(T inValue)
{
	return std::abs(inValue);
}
template<class T>
CR_HD auto FAbs(T inValue)
{
	return std::fabs(inValue);
}
template<class T>
CR_HD auto Floor(T inValue)
{
	return std::floor(inValue);
}
template<class T>
CR_HD auto Ceil(T inValue)
{
	return std::ceil(inValue);
}
template<class T>
CR_HD auto Round(T inValue)
{
	return std::round(inValue);
}
template<class T>
CR_HD auto LRound(T inValue)
{
	return std::lround(inValue);
}
template<class T>
CR_HD auto LLRound(T inValue)
{
	return std::llround(inValue);
}
template<class T>
CR_HD auto NearbyInt(T inValue)
{
	return std::nearbyint(inValue);
}
template<class T>
CR_HD auto Trunc(T inValue)
{
	return std::trunc(inValue);
}
template<class T>
CR_HD auto Sqrt(T inValue)
{
	return std::sqrt(inValue);
}
template<class T>
CR_HD auto Exp(T inValue)
{
	return std::exp(inValue);
}
template<class T>
CR_HD auto Exp2(T inValue)
{
	return std::exp2(inValue);
}
template<class T>
CR_HD auto Log(T inValue)
{
	return std::log(inValue);
}
template<class T>
CR_HD auto Log2(T inValue)
{
	return std::log2(inValue);
}
template<class T>
CR_HD auto Sin(T inValue)
{
	return std::sin(inValue);
}
template<class T>
CR_HD auto Cos(T inValue)
{
	return std::cos(inValue);
}
template<class T>
CR_HD auto Tan(T inValue)
{
	return std::tan(inValue);
}
template<class T>
CR_HD auto Asin(T inValue)
{
	return std::asin(inValue);
}
template<class T>
CR_HD auto Acos(T inValue)
{
	return std::acos(inValue);
}
template<class T>
CR_HD auto Atan(T inValue)
{
	return std::atan(inValue);
}
template<class T>
CR_HD auto Sinh(T inValue)
{
	return std::sinh(inValue);
}
template<class T>
CR_HD auto Cosh(T inValue)
{
	return std::cosh(inValue);
}
template<class T>
CR_HD auto Tanh(T inValue)
{
	return std::tanh(inValue);
}
template<class T>
CR_HD auto Asinh(T inValue)
{
	return std::asinh(inValue);
}
template<class T>
CR_HD auto Acosh(T inValue)
{
	return std::acosh(inValue);
}
template<class T>
CR_HD auto Atanh(T inValue)
{
	return std::atanh(inValue);
}
template<class T>
CR_HD bool IsNan(T inValue)
{
	return std::isnan(inValue);
}
template<class T>
CR_HD bool IsInf(T inValue)
{
	return std::isinf(inValue);
}
template<class T>
CR_HD bool IsFinite(T inValue)
{
	return std::isfinite(inValue);
}
template<class T>
constexpr int BitWidth(T inValue)
{
	return int(std::bit_width(inValue));
}

// --- vector functions -----------------------------------------------------------------------------

template<class V>
CR_HD auto Dot(const V& inA, const V& inB)
{
	return glm::dot(inA, inB);
}
template<class V>
CR_HD auto Cross(const V& inA, const V& inB)
{
	return glm::cross(inA, inB);
}
template<class V>
CR_HD auto Length(const V& inValue)
{
	return glm::length(inValue);
}
template<class V>
CR_HD auto Normalize(const V& inValue)
{
	return glm::normalize(inValue);
}
template<class V>
CR_HD auto Reflect(const V& inIncident, const V& inNormal)
{
	return glm::reflect(inIncident, inNormal);
}
template<class A, class B>
CR_HD auto Mix(const A& inA, const A& inB, const B& inT)
{
	return glm::mix(inA, inB, inT);
}
template<class T>
CR_HD auto Radians(T inDegrees)
{
	return glm::radians(inDegrees);
}
template<class T>
CR_HD auto Degrees(T inRadians)
{
	return glm::degrees(inRadians);
}

} // namespace cr
