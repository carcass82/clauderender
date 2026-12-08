#pragma once

// Importance sampling of the environment cube map, shared by `swpt` and `cudapt` and ported to
// shaders/glsl/pathtrace.rgen. The distribution is a CDF over res x res cells per face, weighted by
// radiance and solid angle. Cell probabilities are always read as cdf differences, so sampling and
// pdf evaluation agree exactly.

#include "cr/CubeMap.h"
#include "cr/Environment.h"
#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

inline constexpr i32 kENVIRONMENT_MAX_RES = 128;

// 6 * res * res cumulative probabilities (ending at 1), res = min(size, kENVIRONMENT_MAX_RES).
// Empty when there is nothing to sample (no environment, or all black).
inline cr::Array<f32> BuildEnvironmentCdf(const Environment& inEnv)
{
	if (!inEnv.IsValid())
	{
		return {};
	}
	const i32 size = inEnv.Size, res = cr::Min(size, kENVIRONMENT_MAX_RES);
	cr::Array<f64> sum(usize(res) * res * 6, 0.0);
	cr::Array<i32> count(sum.size(), 0);
	usize i = 0;
	for (i32 face = 0; face < 6; ++face)
	{
		for (i32 y = 0; y < size; ++y)
		{
			for (i32 x = 0; x < size; ++x, ++i)
			{
				const usize cell = (usize(face) * res + y * res / size) * res + x * res / size;
				const cr::Float3& c = inEnv.Texels[i];
				sum[cell] += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
				++count[cell];
			}
		}
	}
	f64 total = 0.0;
	for (usize cell = 0; cell < sum.size(); ++cell)
	{
		const f64 sc = 2.0 * (f64(cell % res) + 0.5) / res - 1.0;
		const f64 tc = 2.0 * (f64(cell / res % res) + 0.5) / res - 1.0;
		const f64 r2 = 1.0 + sc * sc + tc * tc;
		total += sum[cell] / count[cell] / (r2 * cr::Sqrt(r2)); // solid angle ~ 1 / r^3
		sum[cell] = total;
	}
	if (!(total > 0.0))
	{
		return {};
	}
	cr::Array<f32> cdf(sum.size());
	for (usize cell = 0; cell < sum.size(); ++cell)
	{
		cdf[cell] = f32(sum[cell] / total);
	}
	return cdf;
}

// Solid angle density of the cell holding face coordinates (s, t).
CR_HD inline f32 EnvironmentCellPdf(const f32* inCdf, i32 inRes, i32 inFace, f32 inS, f32 inT)
{
	i32 x = i32(inS * f32(inRes)), y = i32(inT * f32(inRes));
	x = x < 0 ? 0 : (x >= inRes ? inRes - 1 : x);
	y = y < 0 ? 0 : (y >= inRes ? inRes - 1 : y);
	const i32 cell = (inFace * inRes + y) * inRes + x;
	const f32 p = inCdf[cell] - (cell > 0 ? inCdf[cell - 1] : 0.0f);
	const f32 sc = 2.0f * inS - 1.0f, tc = 2.0f * inT - 1.0f;
	const f32 r2 = 1.0f + sc * sc + tc * tc;
	return p * r2 * cr::Sqrt(r2) * f32(inRes) * f32(inRes) * 0.25f;
}

CR_HD inline f32 EnvironmentPdf(const f32* inCdf, i32 inRes, const cr::Float3& inDirection)
{
	const CubeCoord c = CubeFromDirection(CubeFromWorld(inDirection));
	return EnvironmentCellPdf(inCdf, inRes, c.Face, c.S, c.T);
}

// A world direction distributed as EnvironmentPdf(); u0 picks the cell, (u1, u2) the point in it.
CR_HD inline cr::Float3 SampleEnvironment(const f32* inCdf, i32 inRes, f32 inU0, f32 inU1, f32 inU2, f32& outPdf)
{
	i32 low = 0, high = 6 * inRes * inRes - 1; // first cell with cdf > u0
	while (low < high)
	{
		const i32 mid = (low + high) / 2;
		if (inCdf[mid] > inU0)
		{
			high = mid;
		}
		else
		{
			low = mid + 1;
		}
	}
	const i32 face = low / (inRes * inRes);
	const f32 s = (f32(low % inRes) + inU1) / f32(inRes);
	const f32 t = (f32(low / inRes % inRes) + inU2) / f32(inRes);
	outPdf = EnvironmentCellPdf(inCdf, inRes, face, s, t);
	return CubeFromWorld(cr::Normalize(CubeDirection(face, s, t)));
}

} // namespace cr
