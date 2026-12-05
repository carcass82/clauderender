#pragma once

// Image based lighting data for the raster renderer (split sum), computed on the CPU from the
// environment cube. It matches the path tracer's material: Lambert + normalized modified Phong
// (cos^n around the reflection direction), no Fresnel, no occlusion.

#include "cr/Environment.h"

#include <array>
#include <vector>

namespace cr
{

// Prefiltered mips: level l holds the radiance averaged over the lobe with exponent
// 2^(12 - 2.4 l): 4096 ... 1. The n = 1 lobe is the cosine lobe, so the last level is also
// irradiance / pi. shaders/glsl/forward.frag gets these constants through FrameData::ibl.
inline constexpr int kIblSize = 128;
inline constexpr int kIblLevels = 6;
inline constexpr int kIblMaxExponentLog2 = 12; // level 0
// Table of the specular lobe's integral: x = N.V, y = level (0 ... kIblLevels - 1).
inline constexpr int kIblTableSize = 64;

struct Ibl
{
	std::array<std::vector<glm::vec3>, kIblLevels> prefiltered; // 6 faces of (kIblSize >> l)^2
	std::vector<float> table;                                   // kIblTableSize^2
};

float IblExponent(float level);
std::vector<float> BuildIblTable();
Ibl BuildIbl(const Environment& environment);

} // namespace cr
