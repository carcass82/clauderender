#pragma once

// Image based lighting data for the raster renderer (split sum), computed on the CPU from the
// environment cube, and the table of cr/Brdf.h that goes with it.

#include "cr/Environment.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// Prefiltered mips: level l < kIBL_ROUGH_LEVELS holds the radiance averaged over the GGX lobe of
// roughness l / (kIBL_ROUGH_LEVELS - 1) seen head on; the last level that over the cosine lobe
// (irradiance / pi). shaders/glsl/forward.frag gets the level numbers through FrameData::ibl.
inline constexpr i32 kIBL_SIZE = 128;
inline constexpr i32 kIBL_ROUGH_LEVELS = 5;
inline constexpr i32 kIBL_LEVELS = kIBL_ROUGH_LEVELS + 1;

struct Ibl
{
	cr::StaticArray<cr::Array<cr::Float3>, kIBL_LEVELS> Prefiltered; // 6 faces of (kIBL_SIZE >> l)^2
};

// The "DFG" table of cr/Brdf.h's specular lobe (kDFG_SIZE^2), for the raster renderer and the path
// tracers alike.
cr::Array<cr::Float2> BuildDfgTable();
Ibl BuildIbl(const Environment& inEnvironment);

} // namespace cr
