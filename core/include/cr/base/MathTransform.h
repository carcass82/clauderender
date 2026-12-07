#pragma once

// Matrices, quaternions, projections and packed formats (CPU only).

#include "cr/base/Math.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/matrix.hpp>
#include <glm/packing.hpp>

namespace cr
{

template<class M>
auto Inverse(const M& inMatrix)
{
	return glm::inverse(inMatrix);
}
template<class M>
auto Transpose(const M& inMatrix)
{
	return glm::transpose(inMatrix);
}
template<class M>
auto Determinant(const M& inMatrix)
{
	return glm::determinant(inMatrix);
}

inline Float4x4 Translate(const Float4x4& inMatrix, const Float3& inOffset)
{
	return glm::translate(inMatrix, inOffset);
}
inline Float4x4 Scale(const Float4x4& inMatrix, const Float3& inScale)
{
	return glm::scale(inMatrix, inScale);
}
inline Float4x4 Rotate(const Float4x4& inMatrix, float inRadians, const Float3& inAxis)
{
	return glm::rotate(inMatrix, inRadians, inAxis);
}
inline Float4x4 LookAt(const Float3& inEye, const Float3& inCenter, const Float3& inUp)
{
	return glm::lookAt(inEye, inCenter, inUp);
}
inline Float4x4 Perspective(float inFovY, float inAspect, float inNear, float inFar)
{
	return glm::perspective(inFovY, inAspect, inNear, inFar);
}
inline Float4x4 Ortho(float inLeft, float inRight, float inBottom, float inTop, float inNear, float inFar)
{
	return glm::ortho(inLeft, inRight, inBottom, inTop, inNear, inFar);
}
inline Float4x4 ToFloat4x4(const Quaternion& inRotation)
{
	return glm::mat4_cast(inRotation);
}

// Contiguous components of a vector or matrix.
template<class T>
auto DataPtr(T&& inValue)
{
	return glm::value_ptr(inValue);
}
template<class T>
Float2 MakeFloat2(const T* inValues)
{
	return Float2(glm::make_vec2(inValues));
}
template<class T>
Float3 MakeFloat3(const T* inValues)
{
	return Float3(glm::make_vec3(inValues));
}
template<class T>
Float4 MakeFloat4(const T* inValues)
{
	return Float4(glm::make_vec4(inValues));
}

inline u16 PackHalf(float inValue)
{
	return glm::packHalf1x16(inValue);
}
inline float UnpackHalf(u16 inValue)
{
	return glm::unpackHalf1x16(inValue);
}
inline u32 PackHalf2(const Float2& inValue)
{
	return glm::packHalf2x16(inValue);
}
inline Float2 UnpackHalf2(u32 inValue)
{
	return glm::unpackHalf2x16(inValue);
}
inline u64 PackHalf4(const Float4& inValue)
{
	return glm::packHalf4x16(inValue);
}
inline u32 PackUnorm8x4(const Float4& inValue)
{
	return glm::packUnorm4x8(inValue);
}
inline Float4 UnpackUnorm8x4(u32 inValue)
{
	return glm::unpackUnorm4x8(inValue);
}

} // namespace cr
