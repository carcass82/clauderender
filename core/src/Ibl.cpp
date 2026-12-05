#include "Ibl.h"

#include "cr/CubeMap.h"
#include "cr/Random.h"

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
	int size = 0;
	std::vector<glm::vec3> texels;
};

// Box filter: every source texel goes to the destination texel that covers it (to <= from).
Cube Downsample(const std::vector<glm::vec3>& texels, int from, int to)
{
	Cube out{to, std::vector<glm::vec3>(size_t(to) * to * 6, glm::vec3(0.0f))};
	std::vector<int> count(out.texels.size(), 0);
	size_t i = 0;
	for (int face = 0; face < 6; ++face)
	{
		for (int y = 0; y < from; ++y)
		{
			for (int x = 0; x < from; ++x, ++i)
			{
				const size_t o = (size_t(face) * to + y * to / from) * to + x * to / from;
				out.texels[o] += texels[i];
				++count[o];
			}
		}
	}
	for (size_t o = 0; o < out.texels.size(); ++o)
	{
		out.texels[o] /= float(count[o]);
	}
	return out;
}

glm::vec3 Sample(const std::vector<Cube>& chain, const glm::vec3& direction, float lod)
{
	lod = std::clamp(lod, 0.0f, float(chain.size() - 1));
	const int low = int(lod);
	auto level = [&](int l)
	{
		const Cube& c = chain[size_t(l)];
		return SampleCubeBilinear<glm::vec3>(
			direction,
			c.size,
			[&](int face, int x, int y)
			{ return c.texels[(size_t(face) * c.size + y) * c.size + x]; });
	};
	const float t = lod - float(low);
	return t > 0.0f ? level(low) * (1.0f - t) + level(low + 1) * t : level(low);
}

glm::vec2 Hammersley(int i, int count)
{
	uint32_t bits = uint32_t(i), reversed = 0;
	for (int b = 0; b < 32; ++b, bits >>= 1)
	{
		reversed = reversed << 1 | (bits & 1u);
	}
	return {(float(i) + 0.5f) / float(count), float(reversed >> 8) / 16777216.0f};
}

} // namespace

float IblExponent(float level)
{
	return std::exp2(float(kIblMaxExponentLog2) * (1.0f - level / float(kIblLevels - 1)));
}

std::vector<float> BuildIblTable()
{
	constexpr int kSamples = 1024;
	std::vector<float> table(size_t(kIblTableSize) * kIblTableSize);
	for (int y = 0; y < kIblTableSize; ++y)
	{
		const float n = IblExponent(float(y) / (kIblTableSize - 1) * (kIblLevels - 1));
		for (int x = 0; x < kIblTableSize; ++x)
		{
			const float nv = (x + 0.5f) / kIblTableSize;
			// Normal = +Z; R is V mirrored about it.
			const glm::vec3 r(-std::sqrt(1.0f - nv * nv), 0.0f, nv);
			glm::vec3 t, b;
			BuildOrthonormalBasis(r, t, b);
			double sum = 0.0;
			for (int i = 0; i < kSamples; ++i)
			{
				const glm::vec3 local = SamplePhongLobe(Hammersley(i, kSamples), n);
				// Below the surface counts as zero, as in the path tracer.
				sum += std::max(t.z * local.x + b.z * local.y + r.z * local.z, 0.0f);
			}
			// f cos / pdf = (n + 2) / (n + 1) * cos
			table[size_t(y) * kIblTableSize + x] = float(sum / kSamples) * (n + 2.0f) / (n + 1.0f);
		}
	}
	return table;
}

Ibl BuildIbl(const Environment& environment)
{
	std::vector<Cube> chain;
	chain.push_back(
		Downsample(environment.texels, environment.size, std::min(environment.size, 2 * kIblSize)));
	while (chain.back().size > 1)
	{
		chain.push_back(Downsample(chain.back().texels, chain.back().size, chain.back().size / 2));
	}
	const float texelSolidAngle = 4.0f * glm::pi<float>()
	                              / (6.0f * float(chain[0].size) * float(chain[0].size));

	Ibl ibl;
	for (int level = 0; level < kIblLevels; ++level)
	{
		const int size = kIblSize >> level;
		const int samples = level < 3 ? 128 : 1024; // small levels are cheap and wide
		const float n = IblExponent(float(level));

		// The lobe samples around +Z, each with the source mip matching its solid angle (filtered
		// importance sampling: bright small spots do not turn into dots).
		std::vector<glm::vec4> lobe(static_cast<size_t>(samples));
		for (int i = 0; i < samples; ++i)
		{
			const glm::vec3 l = SamplePhongLobe(Hammersley(i, samples), n);
			const float solidAngle = 1.0f / (float(samples) * PhongLobePdf(l.z, n));
			lobe[size_t(i)] = {l, 0.5f * std::log2(solidAngle / texelSolidAngle) + 1.0f};
		}

		std::vector<glm::vec3>& out = ibl.prefiltered[size_t(level)];
		out.resize(size_t(size) * size * 6);
		auto filterFace = [&](int face)
		{
			size_t o = size_t(face) * size * size;
			for (int y = 0; y < size; ++y)
			{
				for (int x = 0; x < size; ++x)
				{
					const glm::vec3 r = glm::normalize(
						CubeDirection(face, (x + 0.5f) / size, (y + 0.5f) / size));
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
			threads[size_t(face)] = std::jthread(filterFace, face);
		}
	}
	ibl.table = BuildIblTable();
	return ibl;
}

} // namespace cr
