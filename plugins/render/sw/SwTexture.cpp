#include "SwTexture.h"

#include <cr/CubeMap.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTransform.h>
#include <cr/base/MathTypes.h>
#include <cr/base/Memory.h>

namespace sw
{

using cr::AddressMode;
using cr::Filter;
using cr::PixelFormat;

namespace
{

const cr::StaticArray<f32, 256>& SrgbToLinearTable()
{
	static const cr::StaticArray<f32, 256> kTABLE = []
	{
		cr::StaticArray<f32, 256> t{};
		for (i32 i = 0; i < 256; ++i)
		{
			f32 c = f32(i) / 255.0f;
			t[usize(i)] = c <= 0.04045f ? c / 12.92f : cr::Pow((c + 0.055f) / 1.055f, 2.4f);
		}
		return t;
	}();
	return kTABLE;
}

f32 LinearToSrgb(f32 inC)
{
	inC = cr::Clamp(inC, 0.0f, 1.0f);
	return inC <= 0.0031308f ? inC * 12.92f : 1.055f * cr::Pow(inC, 1.0f / 2.4f) - 0.055f;
}

u8 ToUnorm8(f32 inV)
{
	return u8(cr::LRound(cr::Clamp(inV, 0.0f, 1.0f) * 255.0f));
}

// Texel index after the address mode, or -1 for the border.
i32 WrapIndex(i32 inI, i32 inSize, AddressMode inMode)
{
	switch (inMode)
	{
	case AddressMode::eREPEAT:
		return ((inI % inSize) + inSize) % inSize;
	case AddressMode::eCLAMP_TO_EDGE:
		return cr::Clamp(inI, 0, inSize - 1);
	case AddressMode::eCLAMP_TO_BORDER:
		return inI < 0 || inI >= inSize ? -1 : inI;
	case AddressMode::eMIRRORED_REPEAT:
	{
		i32 period = 2 * inSize;
		i32 m = ((inI % period) + period) % period;
		return m < inSize ? m : period - 1 - m;
	}
	}
	return 0;
}

cr::Float4 TexelOrBorder(const SwTexture& inTex, const SwSampler& inS, i32 inMip, i32 inLayer, i32 inX, i32 inY)
{
	inX = WrapIndex(inX, inTex.Width(inMip), inS.Desc.Address);
	inY = WrapIndex(inY, inTex.Height(inMip), inS.Desc.Address);
	if (inX < 0 || inY < 0)
	{
		return inS.Desc.BorderColor;
	}
	return inTex.Fetch(inMip, inLayer, inX, inY);
}

cr::Float4 FilterLevel(const SwTexture& inTex, const SwSampler& inS, cr::Float2 inUv, i32 inLayer, i32 inMip, Filter inFilter)
{
	const f32 u = inUv.x * f32(inTex.Width(inMip)), v = inUv.y * f32(inTex.Height(inMip));
	if (inFilter == Filter::eNEAREST)
	{
		return TexelOrBorder(inTex, inS, inMip, inLayer, i32(cr::Floor(u)), i32(cr::Floor(v)));
	}
	const f32 x = u - 0.5f, y = v - 0.5f;
	const i32 x0 = i32(cr::Floor(x)), y0 = i32(cr::Floor(y));
	const f32 fx = x - f32(x0), fy = y - f32(y0);
	cr::Float4 a = TexelOrBorder(inTex, inS, inMip, inLayer, x0, y0), b = TexelOrBorder(inTex, inS, inMip, inLayer, x0 + 1, y0);
	cr::Float4 c = TexelOrBorder(inTex, inS, inMip, inLayer, x0, y0 + 1), d = TexelOrBorder(inTex, inS, inMip, inLayer, x0 + 1, y0 + 1);
	return cr::Mix(cr::Mix(a, b, fx), cr::Mix(c, d, fx), fy);
}

// GL level selection for level of detail `lambda` (texture minification when > c).
cr::Float4 SampleAtLambda(const SwTexture& inTex, const SwSampler& inS, cr::Float2 inUv, i32 inLayer, f32 inLambda)
{
	const cr::SamplerDesc& d = inS.Desc;
	const bool mipmapped = d.Mipmaps && inTex.Mips > 1;
	const f32 c = d.MagFilter == Filter::eLINEAR && d.MinFilter == Filter::eNEAREST && d.Mipmaps ? 0.5f : 0.0f;
	if (!(inLambda > c))
	{
		return FilterLevel(inTex, inS, inUv, inLayer, 0, d.MagFilter);
	}
	if (!mipmapped)
	{
		return FilterLevel(inTex, inS, inUv, inLayer, 0, d.MinFilter);
	}
	const f32 maxLevel = f32(inTex.Mips - 1);
	if (d.MinFilter == Filter::eNEAREST)
	{ // NEAREST_MIPMAP_NEAREST
		i32 level = inLambda <= 0.5f ? 0 : i32(cr::Ceil(inLambda + 0.5f)) - 1;
		return FilterLevel(inTex, inS, inUv, inLayer, cr::Min(level, inTex.Mips - 1), Filter::eNEAREST);
	}
	// LINEAR_MIPMAP_LINEAR
	if (inLambda >= maxLevel)
	{
		return FilterLevel(inTex, inS, inUv, inLayer, inTex.Mips - 1, Filter::eLINEAR);
	}
	const i32 level = i32(cr::Floor(inLambda));
	const f32 t = inLambda - f32(level);
	cr::Float4 a = FilterLevel(inTex, inS, inUv, inLayer, level, Filter::eLINEAR);
	if (t == 0.0f)
	{
		return a;
	}
	return cr::Mix(a, FilterLevel(inTex, inS, inUv, inLayer, level + 1, Filter::eLINEAR), t);
}

bool Compare(cr::CompareOp inOp, f32 inReference, f32 inTexel)
{
	switch (inOp)
	{
	case cr::CompareOp::eNEVER:
		return false;
	case cr::CompareOp::eLESS:
		return inReference < inTexel;
	case cr::CompareOp::eLESS_EQUAL:
		return inReference <= inTexel;
	case cr::CompareOp::eEQUAL:
		return inReference == inTexel;
	case cr::CompareOp::eGREATER_EQUAL:
		return inReference >= inTexel;
	case cr::CompareOp::eGREATER:
		return inReference > inTexel;
	case cr::CompareOp::eNOT_EQUAL:
		return inReference != inTexel;
	case cr::CompareOp::eALWAYS:
		return true;
	}
	return false;
}

f32 CompareTexel(const SwTexture& inTex, const SwSampler& inS, i32 inMip, i32 inLayer, i32 inX, i32 inY, f32 inReference)
{
	return Compare(inS.Desc.CompareFunc, inReference, TexelOrBorder(inTex, inS, inMip, inLayer, inX, inY).x) ? 1.0f : 0.0f;
}

f32 CompareLevel(const SwTexture& inTex, const SwSampler& inS, cr::Float2 inUv, i32 inLayer, i32 inMip, Filter inFilter, f32 inReference)
{
	const f32 u = inUv.x * f32(inTex.Width(inMip)), v = inUv.y * f32(inTex.Height(inMip));
	if (inFilter == Filter::eNEAREST)
	{
		return CompareTexel(inTex, inS, inMip, inLayer, i32(cr::Floor(u)), i32(cr::Floor(v)), inReference);
	}
	const f32 x = u - 0.5f, y = v - 0.5f;
	const i32 x0 = i32(cr::Floor(x)), y0 = i32(cr::Floor(y));
	const f32 fx = x - f32(x0), fy = y - f32(y0);
	f32 a = CompareTexel(inTex, inS, inMip, inLayer, x0, y0, inReference);
	f32 b = CompareTexel(inTex, inS, inMip, inLayer, x0 + 1, y0, inReference);
	f32 c = CompareTexel(inTex, inS, inMip, inLayer, x0, y0 + 1, inReference);
	f32 d = CompareTexel(inTex, inS, inMip, inLayer, x0 + 1, y0 + 1, inReference);
	return cr::Mix(cr::Mix(a, b, fx), cr::Mix(c, d, fx), fy);
}

} // namespace

i32 BytesPerTexel(PixelFormat inFormat)
{
	switch (inFormat)
	{
	case PixelFormat::eR8:
		return 1;
	case PixelFormat::eR_G8:
		return 2;
	case PixelFormat::eR16_F:
		return 2;
	case PixelFormat::eR_G16_F:
		return 4;
	case PixelFormat::eRGB_A16_F:
		return 8;
	case PixelFormat::eR_G32_F:
		return 8;
	case PixelFormat::eRGB_A32_F:
		return 16;
	default:
		return 4; // RGBA8, sRGB, R32F, R32UI, depth (stored as float)
	}
}

bool SwTexture::Create(const cr::TextureDesc& inDesc)
{
	if (inDesc.Format == PixelFormat::eUNKNOWN || inDesc.Width <= 0 || inDesc.Height <= 0)
	{
		return false;
	}
	Type = inDesc.Type;
	Format = inDesc.Format;
	BaseWidth = inDesc.Width;
	BaseHeight = inDesc.Height;
	Layers = Type == cr::TextureType::eCUBE ? 6 : cr::Max(inDesc.Layers, 1);
	const i32 fullChain = 1 + i32(cr::Floor(cr::Log2(f32(cr::Max(BaseWidth, BaseHeight)))));
	Mips = inDesc.MipLevels <= 0 ? fullChain : cr::Min(inDesc.MipLevels, fullChain);
	TexelBytes = BytesPerTexel(Format);
	Levels.resize(usize(Mips));
	for (i32 m = 0; m < Mips; ++m)
	{
		Levels[usize(m)].assign(usize(Width(m)) * Height(m) * Layers * TexelBytes, 0);
	}
	if (cr::IsDepthFormat(Format)) // cleared depth reads as far
	{
		for (auto& level : Levels)
		{
			for (usize i = 0; i < level.size(); i += 4)
			{
				const f32 one = 1.0f;
				cr::MemCopy(&level[i], &one, 4);
			}
		}
	}
	return true;
}

cr::Float4 SwTexture::Fetch(i32 inMip, i32 inLayer, i32 inX, i32 inY) const
{
	const u8* p = Texel(inMip, inLayer, inX, inY);
	auto readFloat = [&](i32 inI)
	{
		f32 v;
		cr::MemCopy(&v, p + 4 * inI, 4);
		return v;
	};
	auto readHalf = [&](i32 inI)
	{
		u16 h;
		cr::MemCopy(&h, p + 2 * inI, 2);
		return cr::UnpackHalf(h);
	};
	switch (Format)
	{
	case PixelFormat::eR8:
		return {p[0] / 255.0f, 0, 0, 1};
	case PixelFormat::eR_G8:
		return {p[0] / 255.0f, p[1] / 255.0f, 0, 1};
	case PixelFormat::eRGB_A8:
		return cr::Float4(p[0], p[1], p[2], p[3]) / 255.0f;
	case PixelFormat::eRGB_A8_S_RGB:
	{
		const auto& lut = SrgbToLinearTable();
		return {lut[p[0]], lut[p[1]], lut[p[2]], p[3] / 255.0f};
	}
	case PixelFormat::eR16_F:
		return {readHalf(0), 0, 0, 1};
	case PixelFormat::eR_G16_F:
		return {readHalf(0), readHalf(1), 0, 1};
	case PixelFormat::eRGB_A16_F:
		return {readHalf(0), readHalf(1), readHalf(2), readHalf(3)};
	case PixelFormat::eR32_F:
	case PixelFormat::eDEPTH32_F:
	case PixelFormat::eDEPTH24_STENCIL8:
		return {readFloat(0), 0, 0, 1};
	case PixelFormat::eR_G32_F:
		return {readFloat(0), readFloat(1), 0, 1};
	case PixelFormat::eRGB_A32_F:
		return {readFloat(0), readFloat(1), readFloat(2), readFloat(3)};
	case PixelFormat::eR32_UI:
	{
		u32 u;
		cr::MemCopy(&u, p, 4);
		return {f32(u), 0, 0, 1};
	}
	case PixelFormat::eUNKNOWN:
		break;
	}
	return {0, 0, 0, 1};
}

void SwTexture::Store(i32 inMip, i32 inLayer, i32 inX, i32 inY, const cr::Float4& inV)
{
	u8* p = Texel(inMip, inLayer, inX, inY);
	auto writeFloat = [&](i32 inI, f32 inValue) { cr::MemCopy(p + 4 * inI, &inValue, 4); };
	auto writeHalf = [&](i32 inI, f32 inValue)
	{
		u16 h = cr::PackHalf(inValue);
		cr::MemCopy(p + 2 * inI, &h, 2);
	};
	switch (Format)
	{
	case PixelFormat::eR8:
		p[0] = ToUnorm8(inV.x);
		break;
	case PixelFormat::eR_G8:
		p[0] = ToUnorm8(inV.x), p[1] = ToUnorm8(inV.y);
		break;
	case PixelFormat::eRGB_A8:
		for (i32 i = 0; i < 4; ++i)
		{
			p[i] = ToUnorm8(inV[i]);
		}
		break;
	case PixelFormat::eRGB_A8_S_RGB:
		for (i32 i = 0; i < 3; ++i)
		{
			p[i] = ToUnorm8(LinearToSrgb(inV[i]));
		}
		p[3] = ToUnorm8(inV.w);
		break;
	case PixelFormat::eR16_F:
		writeHalf(0, inV.x);
		break;
	case PixelFormat::eR_G16_F:
		writeHalf(0, inV.x), writeHalf(1, inV.y);
		break;
	case PixelFormat::eRGB_A16_F:
		for (i32 i = 0; i < 4; ++i)
		{
			writeHalf(i, inV[i]);
		}
		break;
	case PixelFormat::eR32_F:
	case PixelFormat::eDEPTH32_F:
	case PixelFormat::eDEPTH24_STENCIL8:
		writeFloat(0, inV.x);
		break;
	case PixelFormat::eR_G32_F:
		writeFloat(0, inV.x), writeFloat(1, inV.y);
		break;
	case PixelFormat::eRGB_A32_F:
		for (i32 i = 0; i < 4; ++i)
		{
			writeFloat(i, inV[i]);
		}
		break;
	case PixelFormat::eR32_UI:
	{
		u32 u = u32(cr::Max(inV.x, 0.0f));
		cr::MemCopy(p, &u, 4);
		break;
	}
	case PixelFormat::eUNKNOWN:
		break;
	}
}

void SwTexture::GenerateMips()
{
	// 2x2 box filter in linear space (Fetch/Store decode and encode sRGB).
	for (i32 m = 1; m < Mips; ++m)
	{
		for (i32 layer = 0; layer < Layers; ++layer)
		{
			for (i32 y = 0; y < Height(m); ++y)
			{
				for (i32 x = 0; x < Width(m); ++x)
				{
					const i32 sx = cr::Min(2 * x + 1, Width(m - 1) - 1), sy = cr::Min(2 * y + 1, Height(m - 1) - 1);
					cr::Float4 sum = Fetch(m - 1, layer, 2 * x, 2 * y) + Fetch(m - 1, layer, sx, 2 * y) + Fetch(m - 1, layer, 2 * x, sy)
					                 + Fetch(m - 1, layer, sx, sy);
					Store(m, layer, x, y, sum * 0.25f);
				}
			}
		}
	}
}

cr::Float4 SampleLod(const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, i32 inLayer, f32 inLod)
{
	return SampleAtLambda(inTex, inSampler, inUv, cr::Clamp(inLayer, 0, inTex.Layers - 1), inLod);
}

cr::Float4 SampleGrad(
	const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, i32 inLayer, cr::Float2 inDdx, cr::Float2 inDdy, f32 inLodBias)
{
	inLayer = cr::Clamp(inLayer, 0, inTex.Layers - 1);
	const cr::Float2 size(f32(inTex.BaseWidth), f32(inTex.BaseHeight));
	const f32 px = cr::Length(inDdx * size), py = cr::Length(inDdy * size);
	const f32 pMax = cr::Max(px, py), pMin = cr::Min(px, py);
	const f32 maxAniso = inSampler.Desc.MaxAnisotropy;
	if (maxAniso > 1.0f && inTex.Mips > 1 && inSampler.Desc.Mipmaps && pMin > 0.0f && pMax > pMin)
	{
		// EXT_texture_filter_anisotropic reference: N probes along the major axis.
		const i32 n = i32(cr::Min(cr::Ceil(pMax / pMin), maxAniso));
		const f32 lambda = cr::Log2(pMax / f32(n)) + inLodBias;
		const cr::Float2 axis = px > py ? inDdx : inDdy;
		cr::Float4 sum(0.0f);
		for (i32 i = 1; i <= n; ++i)
		{
			sum += SampleAtLambda(inTex, inSampler, inUv + axis * (f32(i) / f32(n + 1) - 0.5f), inLayer, lambda);
		}
		return sum / f32(n);
	}
	return SampleAtLambda(inTex, inSampler, inUv, inLayer, cr::Log2(pMax) + inLodBias);
}

f32 SampleCompare(const SwTexture& inTex,
                  const SwSampler& inSampler,
                  cr::Float2 inUv,
                  i32 inLayer,
                  f32 inReference,
                  cr::Float2 inDdx,
                  cr::Float2 inDdy,
                  bool inExplicitLod,
                  f32 inLod)
{
	inLayer = cr::Clamp(inLayer, 0, inTex.Layers - 1);
	// GL clamps the reference to [0, 1] only for fixed-point depth formats.
	if (inTex.Format == PixelFormat::eDEPTH24_STENCIL8)
	{
		inReference = cr::Clamp(inReference, 0.0f, 1.0f);
	}
	f32 lambda = inLod;
	if (!inExplicitLod)
	{
		const cr::Float2 size(f32(inTex.BaseWidth), f32(inTex.BaseHeight));
		lambda = cr::Log2(cr::Max(cr::Length(inDdx * size), cr::Length(inDdy * size)));
	}
	const cr::SamplerDesc& d = inSampler.Desc;
	if (!(lambda > 0.0f) || !d.Mipmaps || inTex.Mips == 1)
	{
		return CompareLevel(inTex, inSampler, inUv, inLayer, 0, lambda > 0.0f ? d.MinFilter : d.MagFilter, inReference);
	}
	const i32 level = cr::Clamp(i32(cr::LRound(lambda)), 0,
	                            inTex.Mips - 1); // shadow mips: nearest level
	return CompareLevel(inTex, inSampler, inUv, inLayer, level, d.MinFilter, inReference);
}

cr::Float4 SampleCube(const SwTexture& inTex, const cr::Float3& inDirection, f32 inLod)
{
	const f32 level = cr::Clamp(inLod, 0.0f, f32(inTex.Mips - 1));
	const i32 mip = i32(level);
	auto sample = [&](i32 inM)
	{
		return cr::SampleCubeBilinear<cr::Float4>(inDirection,
		                                          inTex.Width(inM),
		                                          [&](i32 inFace, i32 inX, i32 inY) { return inTex.Fetch(inM, inFace, inX, inY); });
	};
	const f32 t = level - f32(mip);
	return t > 0.0f ? sample(mip) * (1.0f - t) + sample(mip + 1) * t : sample(mip);
}

} // namespace sw
