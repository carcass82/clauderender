#pragma once

// Importance sampling of the environment cube map, shared by `pt` and `cuda` and ported to
// shaders/glsl/pathtrace.rgen. The distribution is a CDF over res x res cells per face, weighted by
// radiance and solid angle. Cell probabilities are always read as cdf differences, so sampling and
// pdf evaluation agree exactly.

#include "cr/CubeMap.h"
#include "cr/Environment.h"
#include "cr/HostDevice.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace cr
{

inline constexpr int kEnvironmentMaxRes = 128;

// 6 * res * res cumulative probabilities (ending at 1), res = min(size, kEnvironmentMaxRes).
// Empty when there is nothing to sample (no environment, or all black).
inline std::vector<float> BuildEnvironmentCdf(const Environment& env)
{
	if (!env.IsValid())
	{
		return {};
	}
	const int size = env.size, res = std::min(size, kEnvironmentMaxRes);
	std::vector<double> sum(size_t(res) * res * 6, 0.0);
	std::vector<int> count(sum.size(), 0);
	size_t i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < size; ++y)
		{
			for (int x = 0; x < size; ++x, ++i)
			{
				const size_t cell = (size_t(face) * res + y * res / size) * res + x * res / size;
				const glm::vec3& c = env.texels[i];
				sum[cell] += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
				++count[cell];
			}
		}
	}
	double total = 0.0;
	for (size_t cell = 0; cell < sum.size(); ++cell)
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
	for (size_t cell = 0; cell < sum.size(); ++cell)
	{
		cdf[cell] = float(sum[cell] / total);
	}
	return cdf;
}

// Solid angle density of the cell holding face coordinates (s, t).
CR_HD inline float EnvironmentCellPdf(const float* cdf, int res, int face, float s, float t)
{
	int x = int(s * float(res)), y = int(t * float(res));
	x = x < 0 ? 0 : (x >= res ? res - 1 : x);
	y = y < 0 ? 0 : (y >= res ? res - 1 : y);
	const int cell = (face * res + y) * res + x;
	const float p = cdf[cell] - (cell > 0 ? cdf[cell - 1] : 0.0f);
	const float sc = 2.0f * s - 1.0f, tc = 2.0f * t - 1.0f;
	const float r2 = 1.0f + sc * sc + tc * tc;
	return p * r2 * std::sqrt(r2) * float(res) * float(res) * 0.25f;
}

CR_HD inline float EnvironmentPdf(const float* cdf, int res, const glm::vec3& direction)
{
	const CubeCoord c = CubeFromDirection(CubeFromWorld(direction));
	return EnvironmentCellPdf(cdf, res, c.face, c.s, c.t);
}

// A world direction distributed as EnvironmentPdf(); u0 picks the cell, (u1, u2) the point in it.
CR_HD inline glm::vec3 SampleEnvironment(
	const float* cdf, int res, float u0, float u1, float u2, float& pdf)
{
	int low = 0, high = 6 * res * res - 1; // first cell with cdf > u0
	while (low < high)
	{
		const int mid = (low + high) / 2;
		if (cdf[mid] > u0)
		{
			high = mid;
		}
		else
		{
			low = mid + 1;
		}
	}
	const int face = low / (res * res);
	const float s = (float(low % res) + u1) / float(res);
	const float t = (float(low / res % res) + u2) / float(res);
	pdf = EnvironmentCellPdf(cdf, res, face, s, t);
	return CubeFromWorld(glm::normalize(CubeDirection(face, s, t)));
}

} // namespace cr
