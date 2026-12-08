#include "Ibl.h"

#include "cr/Brdf.h"
#include "cr/CubeMap.h"
#include "cr/Random.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Thread.h"

namespace cr
{

namespace
{

struct Cube
{
	i32 Size = 0;
	cr::Array<cr::Float3> Texels;
};

// Box filter: every source texel goes to the destination texel that covers it (to <= from).
Cube Downsample(const cr::Array<cr::Float3>& inTexels, i32 inFrom, i32 inTo)
{
	Cube out{inTo, cr::Array<cr::Float3>(usize(inTo) * inTo * 6, cr::Float3(0.0f))};
	cr::Array<i32> count(out.Texels.size(), 0);
	usize i = 0;
	for (i32 face = 0; face < 6; ++face)
	{
		for (i32 y = 0; y < inFrom; ++y)
		{
			for (i32 x = 0; x < inFrom; ++x, ++i)
			{
				const usize o = (usize(face) * inTo + y * inTo / inFrom) * inTo + x * inTo / inFrom;
				out.Texels[o] += inTexels[i];
				++count[o];
			}
		}
	}
	for (usize o = 0; o < out.Texels.size(); ++o)
	{
		out.Texels[o] /= f32(count[o]);
	}
	return out;
}

cr::Float3 Sample(const cr::Array<Cube>& inChain, const cr::Float3& inDirection, f32 inLod)
{
	inLod = cr::Clamp(inLod, 0.0f, f32(inChain.size() - 1));
	const i32 low = i32(inLod);
	auto level = [&](i32 inL)
	{
		const Cube& c = inChain[usize(inL)];
		return SampleCubeBilinear<cr::Float3>(inDirection,
		                                      c.Size,
		                                      [&](i32 inFace, i32 inX, i32 inY) { return c.Texels[(usize(inFace) * c.Size + inY) * c.Size + inX]; });
	};
	const f32 t = inLod - f32(low);
	return t > 0.0f ? level(low) * (1.0f - t) + level(low + 1) * t : level(low);
}

cr::Float2 Hammersley(i32 inI, i32 inCount)
{
	u32 bits = u32(inI), reversed = 0;
	for (i32 b = 0; b < 32; ++b, bits >>= 1)
	{
		reversed = reversed << 1 | (bits & 1u);
	}
	return {(f32(inI) + 0.5f) / f32(inCount), f32(reversed >> 8) / 16777216.0f};
}

} // namespace

f32 IblExponent(f32 inLevel)
{
	return cr::Exp2(f32(kIBL_MAX_EXPONENT_LOG2) * (1.0f - inLevel / f32(kIBL_LEVELS - 1)));
}

cr::Array<f32> BuildIblTable()
{
	constexpr i32 kSAMPLES = 1024;
	cr::Array<f32> table(usize(kIBL_TABLE_SIZE) * kIBL_TABLE_SIZE);
	for (i32 y = 0; y < kIBL_TABLE_SIZE; ++y)
	{
		const f32 n = IblExponent(f32(y) / (kIBL_TABLE_SIZE - 1) * (kIBL_LEVELS - 1));
		for (i32 x = 0; x < kIBL_TABLE_SIZE; ++x)
		{
			const f32 nv = (x + 0.5f) / kIBL_TABLE_SIZE;
			// Normal = +Z; R is V mirrored about it.
			const cr::Float3 r(-cr::Sqrt(1.0f - nv * nv), 0.0f, nv);
			cr::Float3 t, b;
			BuildOrthonormalBasis(r, t, b);
			f64 sum = 0.0;
			for (i32 i = 0; i < kSAMPLES; ++i)
			{
				const cr::Float3 local = SamplePhongLobe(Hammersley(i, kSAMPLES), n);
				// Below the surface counts as zero, as in the path tracer.
				sum += cr::Max(t.z * local.x + b.z * local.y + r.z * local.z, 0.0f);
			}
			// f cos / pdf = (n + 2) / (n + 1) * cos
			table[usize(y) * kIBL_TABLE_SIZE + x] = f32(sum / kSAMPLES) * (n + 2.0f) / (n + 1.0f);
		}
	}
	return table;
}

cr::Array<cr::Float2> BuildDfgTable()
{
	constexpr i32 kSAMPLES = 1024;
	cr::Array<cr::Float2> table(usize(kDFG_SIZE) * kDFG_SIZE);
	for (i32 y = 0; y < kDFG_SIZE; ++y)
	{
		const f32 alpha = RoughnessToAlpha(f32(y) / (kDFG_SIZE - 1));
		for (i32 x = 0; x < kDFG_SIZE; ++x)
		{
			const f32 noV = cr::Max(f32(x) / (kDFG_SIZE - 1), 1e-3f);  // not 0: the view would never see the surface
			const cr::Float3 v(cr::Sqrt(1.0f - noV * noV), 0.0f, noV); // normal = +Z
			const f32 g1 = SmithGgxG1(noV, alpha);
			f64 selected = 0.0, all = 0.0;
			for (i32 i = 0; i < kSAMPLES; ++i)
			{
				const cr::Float3 h = SampleGgxVisibleNormal(v, alpha, Hammersley(i, kSAMPLES));
				const f32 voH = cr::Dot(v, h);
				const f32 noL = 2.0f * voH * h.z - v.z;
				if (noL <= 0.0f)
				{
					continue;
				}
				// f cos / pdf without Fresnel = G2 / G1
				const f32 weight = SmithGgxVisibility(noV, noL, alpha) * 4.0f * noV * noL / g1;
				selected += weight * SchlickWeight(voH);
				all += weight;
			}
			table[usize(y) * kDFG_SIZE + x] = {f32(selected / kSAMPLES), f32(all / kSAMPLES)};
		}
	}
	return table;
}

Ibl BuildIbl(const Environment& inEnvironment)
{
	cr::Array<Cube> chain;
	chain.push_back(Downsample(inEnvironment.Texels, inEnvironment.Size, cr::Min(inEnvironment.Size, 2 * kIBL_SIZE)));
	while (chain.back().Size > 1)
	{
		chain.push_back(Downsample(chain.back().Texels, chain.back().Size, chain.back().Size / 2));
	}
	const f32 texelSolidAngle = 4.0f * cr::kPI / (6.0f * f32(chain[0].Size) * f32(chain[0].Size));

	Ibl ibl;
	for (i32 level = 0; level < kIBL_LEVELS; ++level)
	{
		const i32 size = kIBL_SIZE >> level;
		const i32 samples = level < 3 ? 128 : 1024; // small levels are cheap and wide
		const f32 n = IblExponent(f32(level));

		// The lobe samples around +Z, each with the source mip matching its solid angle (filtered
		// importance sampling: bright small spots do not turn into dots).
		cr::Array<cr::Float4> lobe(static_cast<usize>(samples));
		for (i32 i = 0; i < samples; ++i)
		{
			const cr::Float3 l = SamplePhongLobe(Hammersley(i, samples), n);
			const f32 solidAngle = 1.0f / (f32(samples) * PhongLobePdf(l.z, n));
			lobe[usize(i)] = {l, 0.5f * cr::Log2(solidAngle / texelSolidAngle) + 1.0f};
		}

		cr::Array<cr::Float3>& out = ibl.Prefiltered[usize(level)];
		out.resize(usize(size) * size * 6);
		auto filterFace = [&](i32 inFace)
		{
			usize o = usize(inFace) * size * size;
			for (i32 y = 0; y < size; ++y)
			{
				for (i32 x = 0; x < size; ++x)
				{
					const cr::Float3 r = cr::Normalize(CubeDirection(inFace, (x + 0.5f) / size, (y + 0.5f) / size));
					cr::Float3 t, b;
					BuildOrthonormalBasis(r, t, b);
					cr::Float3 sum(0.0f);
					for (const cr::Float4& l : lobe)
					{
						sum += Sample(chain, t * l.x + b * l.y + r * l.z, l.w);
					}
					out[o++] = sum / f32(samples);
				}
			}
		};
		cr::StaticArray<cr::Thread, 6> threads; // one per face, joined at the end of the level
		for (i32 face = 0; face < 6; ++face)
		{
			threads[usize(face)] = cr::Thread(filterFace, face);
		}
	}
	ibl.Table = BuildIblTable();
	return ibl;
}

} // namespace cr
