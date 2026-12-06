#pragma once

#include "cr/HostDevice.h"
#include "cr/Types.h"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cmath>
#include <cstdint>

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
	CR_HD glm::vec2 NextFloat2() { return {NextFloat(), NextFloat()}; }

private:
	u64 State = 0;
	u64 Inc = 1;
};

// Builds tangent t and bitangent b so that (t, b, n) is orthonormal. n must be unit length.
// Duff et al., "Building an Orthonormal Basis, Revisited" (JCGT 2017).
CR_HD inline void BuildOrthonormalBasis(const glm::vec3& inN, glm::vec3& outT, glm::vec3& outB)
{
	float sign = ::copysignf(1.0f, inN.z); // not std::: host-only in CUDA device code with MSVC
	float a = -1.0f / (sign + inN.z);
	float c = inN.x * inN.y * a;
	outT = glm::vec3(1.0f + sign * inN.x * inN.x * a, sign * c, -sign * inN.x);
	outB = glm::vec3(c, sign + inN.y * inN.y * a, -inN.y);
}

// Direction around +Z with pdf = cos(theta) / pi.
CR_HD inline glm::vec3 SampleCosineHemisphere(const glm::vec2& inU)
{
	float r = std::sqrt(inU.x);
	float phi = glm::two_pi<float>() * inU.y;
	return {r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0f, 1.0f - inU.x))};
}

CR_HD inline float CosineHemispherePdf(float inCosTheta)
{
	return inCosTheta * glm::one_over_pi<float>();
}

// Direction around +Z with pdf = (n + 1) / (2 pi) * cos(theta)^n (Phong lobe).
CR_HD inline glm::vec3 SamplePhongLobe(const glm::vec2& inU, float inExponent)
{
	float cosTheta = std::pow(inU.x, 1.0f / (inExponent + 1.0f));
	float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
	float phi = glm::two_pi<float>() * inU.y;
	return {sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta};
}

CR_HD inline float PhongLobePdf(float inCosTheta, float inExponent)
{
	return inCosTheta <= 0.0f ? 0.0f
	                          : (inExponent + 1.0f) * glm::one_over_two_pi<float>() * std::pow(inCosTheta, inExponent);
}

} // namespace cr
