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
	int Face;
	float S, T; // 0..1
};

CR_HD inline CubeCoord CubeFromDirection(const glm::vec3& inD)
{
	const float ax = std::fabs(inD.x), ay = std::fabs(inD.y), az = std::fabs(inD.z);
	int face;
	float sc, tc, ma;
	if (az >= ax && az >= ay)
	{
		face = inD.z < 0.0f ? 5 : 4;
		sc = inD.z < 0.0f ? -inD.x : inD.x;
		tc = -inD.y;
		ma = az;
	}
	else if (ay >= ax)
	{
		face = inD.y < 0.0f ? 3 : 2;
		sc = inD.x;
		tc = inD.y < 0.0f ? -inD.z : inD.z;
		ma = ay;
	}
	else
	{
		face = inD.x < 0.0f ? 1 : 0;
		sc = inD.x < 0.0f ? inD.z : -inD.z;
		tc = -inD.y;
		ma = ax;
	}
	return {face, 0.5f * (sc / ma + 1.0f), 0.5f * (tc / ma + 1.0f)};
}

// Cube maps are left-handed (seen from inside, as in D3D, GL and Vulkan) and the world is right-handed:
// sky lookups negate Z, so the images are not mirrored. The +Z face is ahead of a camera looking -Z.
CR_HD inline glm::vec3 CubeFromWorld(const glm::vec3& inD)
{
	return {inD.x, inD.y, -inD.z};
}

// Inverse of the table above. (s, t) outside 0..1 point past the face's edge.
CR_HD inline glm::vec3 CubeDirection(int inFace, float inS, float inT)
{
	const float sc = 2.0f * inS - 1.0f, tc = 2.0f * inT - 1.0f;
	switch (inFace)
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
CR_HD T SampleCubeBilinear(const glm::vec3& inDirection, int inSize, const Fetch& inFetch)
{
	const CubeCoord c = CubeFromDirection(inDirection);
	const float x = c.S * inSize - 0.5f, y = c.T * inSize - 0.5f;
	const float fx = std::floor(x), fy = std::floor(y);
	const float tx = x - fx, ty = y - fy;
	auto texel = [&](int inIx, int inIy)
	{
		int face = c.Face;
		if (inIx < 0 || inIy < 0 || inIx >= inSize || inIy >= inSize)
		{
			const CubeCoord n = CubeFromDirection(CubeDirection(face, (inIx + 0.5f) / inSize, (inIy + 0.5f) / inSize));
			face = n.Face;
			inIx = int(n.S * inSize);
			inIy = int(n.T * inSize);
			inIx = inIx < 0 ? 0 : (inIx >= inSize ? inSize - 1 : inIx);
			inIy = inIy < 0 ? 0 : (inIy >= inSize ? inSize - 1 : inIy);
		}
		return T(inFetch(face, inIx, inIy));
	};
	const int ix = int(fx), iy = int(fy);
	const T top = texel(ix, iy) * (1.0f - tx) + texel(ix + 1, iy) * tx;
	const T bottom = texel(ix, iy + 1) * (1.0f - tx) + texel(ix + 1, iy + 1) * tx;
	return top * (1.0f - ty) + bottom * ty;
}

} // namespace cr
