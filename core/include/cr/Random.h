#pragma once

#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// PCG32 random number generator (O'Neill, pcg-random.org). Small, fast, good quality.
// Use a different `sequence` per pixel / thread to get independent streams.
class Pcg32
{
public:
	CR_HD explicit Pcg32(u64 inSeed = 0x853c49e6748fea9bULL, u64 inSequence = 0xda3e39cb94b95bdbULL)
	{
		Inc = (inSequence << 1u) | 1u;
		NextUInt();
		State += inSeed;
		NextUInt();
	}

	CR_HD u32 NextUInt()
	{
		u64 old = State;
		State = old * 6364136223846793005ULL + Inc;
		auto xorShifted = u32(((old >> 18u) ^ old) >> 27u);
		auto rot = u32(old >> 59u);
		return (xorShifted >> rot) | (xorShifted << ((32u - rot) & 31u));
	}

	// Uniform in [0, 1).
	CR_HD float NextFloat() { return float(NextUInt() >> 8) * 0x1p-24f; }
	CR_HD cr::Float2 NextFloat2() { return {NextFloat(), NextFloat()}; }

private:
	u64 State = 0;
	u64 Inc = 1;
};

// Builds tangent t and bitangent b so that (t, b, n) is orthonormal. n must be unit length.
// Duff et al., "Building an Orthonormal Basis, Revisited" (JCGT 2017).
CR_HD inline void BuildOrthonormalBasis(const cr::Float3& inN, cr::Float3& outT, cr::Float3& outB)
{
	float sign = ::copysignf(1.0f, inN.z); // not std::: host-only in CUDA device code with MSVC
	float a = -1.0f / (sign + inN.z);
	float c = inN.x * inN.y * a;
	outT = cr::Float3(1.0f + sign * inN.x * inN.x * a, sign * c, -sign * inN.x);
	outB = cr::Float3(c, sign + inN.y * inN.y * a, -inN.y);
}

// Direction around +Z with pdf = cos(theta) / pi.
CR_HD inline cr::Float3 SampleCosineHemisphere(const cr::Float2& inU)
{
	float r = cr::Sqrt(inU.x);
	float phi = cr::kTWO_PI * inU.y;
	return {r * cr::Cos(phi), r * cr::Sin(phi), cr::Sqrt(cr::Max(0.0f, 1.0f - inU.x))};
}

CR_HD inline float CosineHemispherePdf(float inCosTheta)
{
	return inCosTheta * cr::kONE_OVER_PI;
}

// Direction around +Z with pdf = (n + 1) / (2 pi) * cos(theta)^n (Phong lobe).
CR_HD inline cr::Float3 SamplePhongLobe(const cr::Float2& inU, float inExponent)
{
	float cosTheta = cr::Pow(inU.x, 1.0f / (inExponent + 1.0f));
	float sinTheta = cr::Sqrt(cr::Max(0.0f, 1.0f - cosTheta * cosTheta));
	float phi = cr::kTWO_PI * inU.y;
	return {sinTheta * cr::Cos(phi), sinTheta * cr::Sin(phi), cosTheta};
}

CR_HD inline float PhongLobePdf(float inCosTheta, float inExponent)
{
	return inCosTheta <= 0.0f ? 0.0f : (inExponent + 1.0f) * cr::kONE_OVER_TWO_PI * cr::Pow(inCosTheta, inExponent);
}

} // namespace cr
