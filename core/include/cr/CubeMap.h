#pragma once

// Cube map lookup shared by the CPU path tracer, CUDA and the software rasterizer, ported to GLSL in
// shaders/glsl/pathtrace.rgen. Faces are +X, -X, +Y, -Y, +Z, -Z and the face / (s, t) selection is the
// table of the OpenGL and Vulkan specifications, so the results match hardware samplerCube. Texel row 0
// is t = 0, the first uploaded row.

#include "cr/HostDevice.h"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cmath>

namespace cr
{

struct CubeCoord
{
	int face;
	float s, t; // 0..1
};

CR_HD inline CubeCoord CubeFromDirection(const glm::vec3& d)
{
	const float ax = std::fabs(d.x), ay = std::fabs(d.y), az = std::fabs(d.z);
	int face;
	float sc, tc, ma;
	if (az >= ax && az >= ay)
	{
		face = d.z < 0.0f ? 5 : 4;
		sc = d.z < 0.0f ? -d.x : d.x;
		tc = -d.y;
		ma = az;
	}
	else if (ay >= ax)
	{
		face = d.y < 0.0f ? 3 : 2;
		sc = d.x;
		tc = d.y < 0.0f ? -d.z : d.z;
		ma = ay;
	}
	else
	{
		face = d.x < 0.0f ? 1 : 0;
		sc = d.x < 0.0f ? d.z : -d.z;
		tc = -d.y;
		ma = ax;
	}
	return {face, 0.5f * (sc / ma + 1.0f), 0.5f * (tc / ma + 1.0f)};
}

// Cube maps are left-handed (seen from inside, as in D3D, GL and Vulkan) and the world is right-handed:
// sky lookups negate Z, so the images are not mirrored. The +Z face is ahead of a camera looking -Z.
CR_HD inline glm::vec3 CubeFromWorld(const glm::vec3& d)
{
	return {d.x, d.y, -d.z};
}

// Inverse of the table above. (s, t) outside 0..1 point past the face's edge.
CR_HD inline glm::vec3 CubeDirection(int face, float s, float t)
{
	const float sc = 2.0f * s - 1.0f, tc = 2.0f * t - 1.0f;
	switch (face)
	{
	case 0:
		return {1.0f, -tc, -sc};
	case 1:
		return {-1.0f, -tc, sc};
	case 2:
		return {sc, 1.0f, tc};
	case 3:
		return {sc, -1.0f, -tc};
	case 4:
		return {sc, -tc, 1.0f};
	default:
		return {-sc, -tc, -1.0f};
	}
}

// Bilinear and seamless: texels past an edge come from the neighbouring face. `fetch(face, x, y)`
// returns one texel of a size x size face.
template<typename T, typename Fetch>
CR_HD T SampleCubeBilinear(const glm::vec3& direction, int size, const Fetch& fetch)
{
	const CubeCoord c = CubeFromDirection(direction);
	const float x = c.s * size - 0.5f, y = c.t * size - 0.5f;
	const float fx = std::floor(x), fy = std::floor(y);
	const float tx = x - fx, ty = y - fy;
	auto texel = [&](int ix, int iy)
	{
		int face = c.face;
		if (ix < 0 || iy < 0 || ix >= size || iy >= size)
		{
			const CubeCoord n = CubeFromDirection(
				CubeDirection(face, (ix + 0.5f) / size, (iy + 0.5f) / size));
			face = n.face;
			ix = int(n.s * size);
			iy = int(n.t * size);
			ix = ix < 0 ? 0 : (ix >= size ? size - 1 : ix);
			iy = iy < 0 ? 0 : (iy >= size ? size - 1 : iy);
		}
		return T(fetch(face, ix, iy));
	};
	const int ix = int(fx), iy = int(fy);
	const T top = texel(ix, iy) * (1.0f - tx) + texel(ix + 1, iy) * tx;
	const T bottom = texel(ix, iy + 1) * (1.0f - tx) + texel(ix + 1, iy + 1) * tx;
	return top * (1.0f - ty) + bottom * ty;
}

} // namespace cr
