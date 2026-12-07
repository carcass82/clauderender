#pragma once

// Image based lighting data for the raster renderer (split sum), computed on the CPU from the
// environment cube. It matches the path tracer's material: Lambert + normalized modified Phong
// (cos^n around the reflection direction), no Fresnel, no occlusion.

#include "cr/Environment.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// Prefiltered mips: level l holds the radiance averaged over the lobe with exponent
// 2^(12 - 2.4 l): 4096 ... 1. The n = 1 lobe is the cosine lobe, so the last level is also
// irradiance / pi. shaders/glsl/forward.frag gets these constants through FrameData::ibl.
inline constexpr int kIBL_SIZE = 128;
inline constexpr int kIBL_LEVELS = 6;
inline constexpr int kIBL_MAX_EXPONENT_LOG2 = 12; // level 0
// Table of the specular lobe's integral: x = N.V, y = level (0 ... kIBL_LEVELS - 1).
inline constexpr int kIBL_TABLE_SIZE = 64;

struct Ibl
{
	cr::StaticArray<cr::Array<cr::Float3>, kIBL_LEVELS> Prefiltered; // 6 faces of (kIBL_SIZE >> l)^2
	cr::Array<float> Table;                                          // kIBL_TABLE_SIZE^2
};

float IblExponent(float inLevel);
cr::Array<float> BuildIblTable();
Ibl BuildIbl(const Environment& inEnvironment);

} // namespace cr
