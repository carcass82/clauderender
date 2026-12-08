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
inline constexpr i32 kIBL_SIZE = 128;
inline constexpr i32 kIBL_LEVELS = 6;
inline constexpr i32 kIBL_MAX_EXPONENT_LOG2 = 12; // level 0
// Table of the specular lobe's integral: x = N.V, y = level (0 ... kIBL_LEVELS - 1).
inline constexpr i32 kIBL_TABLE_SIZE = 64;

struct Ibl
{
	cr::StaticArray<cr::Array<cr::Float3>, kIBL_LEVELS> Prefiltered; // 6 faces of (kIBL_SIZE >> l)^2
	cr::Array<f32> Table;                                            // kIBL_TABLE_SIZE^2
};

f32 IblExponent(f32 inLevel);
cr::Array<f32> BuildIblTable();
// The "DFG" table of cr/Brdf.h's specular lobe (kDFG_SIZE^2), for the raster renderer and the path
// tracers alike. Not used by them yet.
cr::Array<cr::Float2> BuildDfgTable();
Ibl BuildIbl(const Environment& inEnvironment);

} // namespace cr
