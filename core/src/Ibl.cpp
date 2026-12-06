#include "Ibl.h"

#include "cr/CubeMap.h"
#include "cr/Random.h"
#include "cr/Types.h"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <cmath>
#include <thread>

namespace cr
{

namespace
{

struct Cube
{
	int Size = 0;
	std::vector<glm::vec3> Texels;
};

// Box filter: every source texel goes to the destination texel that covers it (to <= from).
Cube Downsample(const std::vector<glm::vec3>& inTexels, int inFrom, int inTo)
{
	Cube out{inTo, std::vector<glm::vec3>(usize(inTo) * inTo * 6, glm::vec3(0.0f))};
	std::vector<int> count(out.Texels.size(), 0);
	usize i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < inFrom; ++y)
		{
			for (int x = 0; x < inFrom; ++x, ++i)
			{
				const usize o = (usize(face) * inTo + y * inTo / inFrom) * inTo + x * inTo / inFrom;
				out.Texels[o] += inTexels[i];
				++count[o];
			}
		}
	}
	for (usize o = 0; o < out.Texels.size(); ++o)
	{
		out.Texels[o] /= float(count[o]);
	}
	return out;
}

glm::vec3 Sample(const std::vector<Cube>& inChain, const glm::vec3& inDirection, float inLod)
{
	inLod = std::clamp(inLod, 0.0f, float(inChain.size() - 1));
	const int low = int(inLod);
	auto level = [&](int inL)
	{
		const Cube& c = inChain[usize(inL)];
		return SampleCubeBilinear<glm::vec3>(inDirection,
		                                     c.Size,
		                                     [&](int inFace, int inX, int inY)
		                                     { return c.Texels[(usize(inFace) * c.Size + inY) * c.Size + inX]; });
	};
	const float t = inLod - float(low);
	return t > 0.0f ? level(low) * (1.0f - t) + level(low + 1) * t : level(low);
}

glm::vec2 Hammersley(int inI, int inCount)
{
	u32 bits = u32(inI), reversed = 0;
	for (int b = 0; b < 32; ++b, bits >>= 1)
	{
		reversed = reversed << 1 | (bits & 1u);
	}
	return {(float(inI) + 0.5f) / float(inCount), float(reversed >> 8) / 16777216.0f};
}

} // namespace

float IblExponent(float inLevel)
{
	return std::exp2(float(kIBL_MAX_EXPONENT_LOG2) * (1.0f - inLevel / float(kIBL_LEVELS - 1)));
}

std::vector<float> BuildIblTable()
{
	constexpr int kSAMPLES = 1024;
	std::vector<float> table(usize(kIBL_TABLE_SIZE) * kIBL_TABLE_SIZE);
	for (int y = 0; y < kIBL_TABLE_SIZE; ++y)
	{
		const float n = IblExponent(float(y) / (kIBL_TABLE_SIZE - 1) * (kIBL_LEVELS - 1));
		for (int x = 0; x < kIBL_TABLE_SIZE; ++x)
		{
			const float nv = (x + 0.5f) / kIBL_TABLE_SIZE;
			// Normal = +Z; R is V mirrored about it.
			const glm::vec3 r(-std::sqrt(1.0f - nv * nv), 0.0f, nv);
			glm::vec3 t, b;
			BuildOrthonormalBasis(r, t, b);
			double sum = 0.0;
			for (int i = 0; i < kSAMPLES; ++i)
			{
				const glm::vec3 local = SamplePhongLobe(Hammersley(i, kSAMPLES), n);
				// Below the surface counts as zero, as in the path tracer.
				sum += std::max(t.z * local.x + b.z * local.y + r.z * local.z, 0.0f);
			}
			// f cos / pdf = (n + 2) / (n + 1) * cos
			table[usize(y) * kIBL_TABLE_SIZE + x] = float(sum / kSAMPLES) * (n + 2.0f) / (n + 1.0f);
		}
	}
	return table;
}

Ibl BuildIbl(const Environment& inEnvironment)
{
	std::vector<Cube> chain;
	chain.push_back(Downsample(inEnvironment.Texels, inEnvironment.Size, std::min(inEnvironment.Size, 2 * kIBL_SIZE)));
	while (chain.back().Size > 1)
	{
		chain.push_back(Downsample(chain.back().Texels, chain.back().Size, chain.back().Size / 2));
	}
	const float texelSolidAngle = 4.0f * glm::pi<float>() / (6.0f * float(chain[0].Size) * float(chain[0].Size));

	Ibl ibl;
	for (int level = 0; level < kIBL_LEVELS; ++level)
	{
		const int size = kIBL_SIZE >> level;
		const int samples = level < 3 ? 128 : 1024; // small levels are cheap and wide
		const float n = IblExponent(float(level));

		// The lobe samples around +Z, each with the source mip matching its solid angle (filtered
		// importance sampling: bright small spots do not turn into dots).
		std::vector<glm::vec4> lobe(static_cast<usize>(samples));
		for (int i = 0; i < samples; ++i)
		{
			const glm::vec3 l = SamplePhongLobe(Hammersley(i, samples), n);
			const float solidAngle = 1.0f / (float(samples) * PhongLobePdf(l.z, n));
			lobe[usize(i)] = {l, 0.5f * std::log2(solidAngle / texelSolidAngle) + 1.0f};
		}

		std::vector<glm::vec3>& out = ibl.Prefiltered[usize(level)];
		out.resize(usize(size) * size * 6);
		auto filterFace = [&](int inFace)
		{
			usize o = usize(inFace) * size * size;
			for (int y = 0; y < size; ++y)
			{
				for (int x = 0; x < size; ++x)
				{
					const glm::vec3 r = glm::normalize(CubeDirection(inFace, (x + 0.5f) / size, (y + 0.5f) / size));
					glm::vec3 t, b;
					BuildOrthonormalBasis(r, t, b);
					glm::vec3 sum(0.0f);
					for (const glm::vec4& l : lobe)
					{
						sum += Sample(chain, t * l.x + b * l.y + r * l.z, l.w);
					}
					out[o++] = sum / float(samples);
				}
			}
		};
		std::array<std::jthread, 6> threads; // one per face, joined at the end of the level
		for (int face = 0; face < 6; ++face)
		{
			threads[usize(face)] = std::jthread(filterFace, face);
		}
	}
	ibl.Table = BuildIblTable();
	return ibl;
}

} // namespace cr
