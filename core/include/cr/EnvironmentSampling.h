#pragma once

// Importance sampling of the environment cube map, shared by `pt` and `cuda` and ported to
// shaders/glsl/pathtrace.rgen. The distribution is a CDF over res x res cells per face, weighted by
// radiance and solid angle. Cell probabilities are always read as cdf differences, so sampling and
// pdf evaluation agree exactly.

#include "cr/CubeMap.h"
#include "cr/Environment.h"
#include "cr/HostDevice.h"
#include "cr/Types.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace cr
{

inline constexpr int kENVIRONMENT_MAX_RES = 128;

// 6 * res * res cumulative probabilities (ending at 1), res = min(size, kENVIRONMENT_MAX_RES).
// Empty when there is nothing to sample (no environment, or all black).
inline std::vector<float> BuildEnvironmentCdf(const Environment& inEnv)
{
	if (!inEnv.IsValid())
	{
		return {};
	}
	const int size = inEnv.Size, res = std::min(size, kENVIRONMENT_MAX_RES);
	std::vector<double> sum(usize(res) * res * 6, 0.0);
	std::vector<int> count(sum.size(), 0);
	usize i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < size; ++y)
		{
			for (int x = 0; x < size; ++x, ++i)
			{
				const usize cell = (usize(face) * res + y * res / size) * res + x * res / size;
				const glm::vec3& c = inEnv.Texels[i];
				sum[cell] += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
				++count[cell];
			}
		}
	}
	double total = 0.0;
	for (usize cell = 0; cell < sum.size(); ++cell)
	{
		const double sc = 2.0 * (double(cell % res) + 0.5) / res - 1.0;
		const double tc = 2.0 * (double(cell / res % res) + 0.5) / res - 1.0;
		const double r2 = 1.0 + sc * sc + tc * tc;
		total += sum[cell] / count[cell] / (r2 * std::sqrt(r2)); // solid angle ~ 1 / r^3
		sum[cell] = total;
	}
	if (!(total > 0.0))
	{
		return {};
	}
	std::vector<float> cdf(sum.size());
	for (usize cell = 0; cell < sum.size(); ++cell)
	{
		cdf[cell] = float(sum[cell] / total);
	}
	return cdf;
}

// Solid angle density of the cell holding face coordinates (s, t).
CR_HD inline float EnvironmentCellPdf(const float* inCdf, int inRes, int inFace, float inS, float inT)
{
	int x = int(inS * float(inRes)), y = int(inT * float(inRes));
	x = x < 0 ? 0 : (x >= inRes ? inRes - 1 : x);
	y = y < 0 ? 0 : (y >= inRes ? inRes - 1 : y);
	const int cell = (inFace * inRes + y) * inRes + x;
	const float p = inCdf[cell] - (cell > 0 ? inCdf[cell - 1] : 0.0f);
	const float sc = 2.0f * inS - 1.0f, tc = 2.0f * inT - 1.0f;
	const float r2 = 1.0f + sc * sc + tc * tc;
	return p * r2 * std::sqrt(r2) * float(inRes) * float(inRes) * 0.25f;
}

CR_HD inline float EnvironmentPdf(const float* inCdf, int inRes, const glm::vec3& inDirection)
{
	const CubeCoord c = CubeFromDirection(CubeFromWorld(inDirection));
	return EnvironmentCellPdf(inCdf, inRes, c.Face, c.S, c.T);
}

// A world direction distributed as EnvironmentPdf(); u0 picks the cell, (u1, u2) the point in it.
CR_HD inline glm::vec3 SampleEnvironment(const float* inCdf, int inRes, float inU0, float inU1, float inU2, float& outPdf)
{
	int low = 0, high = 6 * inRes * inRes - 1; // first cell with cdf > u0
	while (low < high)
	{
		const int mid = (low + high) / 2;
		if (inCdf[mid] > inU0)
		{
			high = mid;
		}
		else
		{
			low = mid + 1;
		}
	}
	const int face = low / (inRes * inRes);
	const float s = (float(low % inRes) + inU1) / float(inRes);
	const float t = (float(low / inRes % inRes) + inU2) / float(inRes);
	outPdf = EnvironmentCellPdf(inCdf, inRes, face, s, t);
	return CubeFromWorld(glm::normalize(CubeDirection(face, s, t)));
}

} // namespace cr
