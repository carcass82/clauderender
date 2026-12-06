#include "SwTexture.h"

#include <cr/CubeMap.h>
#include <cr/Types.h>

#include <glm/common.hpp>
#include <glm/exponential.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/packing.hpp>

#include <array>
#include <cmath>
#include <cstring>

namespace sw
{

using cr::AddressMode;
using cr::Filter;
using cr::Format;

namespace
{

const std::array<float, 256>& SrgbToLinearTable()
{
	static const std::array<float, 256> kTABLE = []
	{
		std::array<float, 256> t{};
		for (int i = 0; i < 256; ++i)
		{
			float c = float(i) / 255.0f;
			t[usize(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
		}
		return t;
	}();
	return kTABLE;
}

float LinearToSrgb(float inC)
{
	inC = std::clamp(inC, 0.0f, 1.0f);
	return inC <= 0.0031308f ? inC * 12.92f : 1.055f * std::pow(inC, 1.0f / 2.4f) - 0.055f;
}

u8 ToUnorm8(float inV)
{
	return u8(std::lround(std::clamp(inV, 0.0f, 1.0f) * 255.0f));
}

// Texel index after the address mode, or -1 for the border.
int WrapIndex(int inI, int inSize, AddressMode inMode)
{
	switch (inMode)
	{
	case AddressMode::eREPEAT:
		return ((inI % inSize) + inSize) % inSize;
	case AddressMode::eCLAMP_TO_EDGE:
		return std::clamp(inI, 0, inSize - 1);
	case AddressMode::eCLAMP_TO_BORDER:
		return inI < 0 || inI >= inSize ? -1 : inI;
	case AddressMode::eMIRRORED_REPEAT:
	{
		int period = 2 * inSize;
		int m = ((inI % period) + period) % period;
		return m < inSize ? m : period - 1 - m;
	}
	}
	return 0;
}

glm::vec4 TexelOrBorder(const SwTexture& inTex, const SwSampler& inS, int inMip, int inLayer, int inX, int inY)
{
	inX = WrapIndex(inX, inTex.Width(inMip), inS.Desc.Address);
	inY = WrapIndex(inY, inTex.Height(inMip), inS.Desc.Address);
	if (inX < 0 || inY < 0)
	{
		return inS.Desc.BorderColor;
	}
	return inTex.Fetch(inMip, inLayer, inX, inY);
}

glm::vec4 FilterLevel(
	const SwTexture& inTex, const SwSampler& inS, glm::vec2 inUv, int inLayer, int inMip, Filter inFilter)
{
	const float u = inUv.x * float(inTex.Width(inMip)), v = inUv.y * float(inTex.Height(inMip));
	if (inFilter == Filter::eNEAREST)
	{
		return TexelOrBorder(inTex, inS, inMip, inLayer, int(std::floor(u)), int(std::floor(v)));
	}
	const float x = u - 0.5f, y = v - 0.5f;
	const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
	const float fx = x - float(x0), fy = y - float(y0);
	glm::vec4 a = TexelOrBorder(inTex, inS, inMip, inLayer, x0, y0),
			  b = TexelOrBorder(inTex, inS, inMip, inLayer, x0 + 1, y0);
	glm::vec4 c = TexelOrBorder(inTex, inS, inMip, inLayer, x0, y0 + 1),
			  d = TexelOrBorder(inTex, inS, inMip, inLayer, x0 + 1, y0 + 1);
	return glm::mix(glm::mix(a, b, fx), glm::mix(c, d, fx), fy);
}

// GL level selection for level of detail `lambda` (texture minification when > c).
glm::vec4 SampleAtLambda(const SwTexture& inTex, const SwSampler& inS, glm::vec2 inUv, int inLayer, float inLambda)
{
	const cr::SamplerDesc& d = inS.Desc;
	const bool mipmapped = d.Mipmaps && inTex.Mips > 1;
	const float c = d.MagFilter == Filter::eLINEAR && d.MinFilter == Filter::eNEAREST && d.Mipmaps ? 0.5f : 0.0f;
	if (!(inLambda > c))
	{
		return FilterLevel(inTex, inS, inUv, inLayer, 0, d.MagFilter);
	}
	if (!mipmapped)
	{
		return FilterLevel(inTex, inS, inUv, inLayer, 0, d.MinFilter);
	}
	const float maxLevel = float(inTex.Mips - 1);
	if (d.MinFilter == Filter::eNEAREST)
	{ // NEAREST_MIPMAP_NEAREST
		int level = inLambda <= 0.5f ? 0 : int(std::ceil(inLambda + 0.5f)) - 1;
		return FilterLevel(inTex, inS, inUv, inLayer, std::min(level, inTex.Mips - 1), Filter::eNEAREST);
	}
	// LINEAR_MIPMAP_LINEAR
	if (inLambda >= maxLevel)
	{
		return FilterLevel(inTex, inS, inUv, inLayer, inTex.Mips - 1, Filter::eLINEAR);
	}
	const int level = int(std::floor(inLambda));
	const float t = inLambda - float(level);
	glm::vec4 a = FilterLevel(inTex, inS, inUv, inLayer, level, Filter::eLINEAR);
	if (t == 0.0f)
	{
		return a;
	}
	return glm::mix(a, FilterLevel(inTex, inS, inUv, inLayer, level + 1, Filter::eLINEAR), t);
}

bool Compare(cr::CompareOp inOp, float inReference, float inTexel)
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

float CompareTexel(
	const SwTexture& inTex, const SwSampler& inS, int inMip, int inLayer, int inX, int inY, float inReference)
{
	return Compare(inS.Desc.CompareOp, inReference, TexelOrBorder(inTex, inS, inMip, inLayer, inX, inY).x) ? 1.0f
	                                                                                                       : 0.0f;
}

float CompareLevel(const SwTexture& inTex,
                   const SwSampler& inS,
                   glm::vec2 inUv,
                   int inLayer,
                   int inMip,
                   Filter inFilter,
                   float inReference)
{
	const float u = inUv.x * float(inTex.Width(inMip)), v = inUv.y * float(inTex.Height(inMip));
	if (inFilter == Filter::eNEAREST)
	{
		return CompareTexel(inTex, inS, inMip, inLayer, int(std::floor(u)), int(std::floor(v)), inReference);
	}
	const float x = u - 0.5f, y = v - 0.5f;
	const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
	const float fx = x - float(x0), fy = y - float(y0);
	float a = CompareTexel(inTex, inS, inMip, inLayer, x0, y0, inReference);
	float b = CompareTexel(inTex, inS, inMip, inLayer, x0 + 1, y0, inReference);
	float c = CompareTexel(inTex, inS, inMip, inLayer, x0, y0 + 1, inReference);
	float d = CompareTexel(inTex, inS, inMip, inLayer, x0 + 1, y0 + 1, inReference);
	return glm::mix(glm::mix(a, b, fx), glm::mix(c, d, fx), fy);
}

} // namespace

int BytesPerTexel(Format inFormat)
{
	switch (inFormat)
	{
	case Format::eR8:
		return 1;
	case Format::eR_G8:
		return 2;
	case Format::eR16_F:
		return 2;
	case Format::eR_G16_F:
		return 4;
	case Format::eRGB_A16_F:
		return 8;
	case Format::eR_G32_F:
		return 8;
	case Format::eRGB_A32_F:
		return 16;
	default:
		return 4; // RGBA8, sRGB, R32F, R32UI, depth (stored as float)
	}
}

bool SwTexture::Create(const cr::TextureDesc& inDesc)
{
	if (inDesc.Format == Format::eUNKNOWN || inDesc.Width <= 0 || inDesc.Height <= 0)
	{
		return false;
	}
	Type = inDesc.Type;
	Format = inDesc.Format;
	BaseWidth = inDesc.Width;
	BaseHeight = inDesc.Height;
	Layers = Type == cr::TextureType::eCUBE ? 6 : std::max(inDesc.Layers, 1);
	const int fullChain = 1 + int(std::floor(std::log2(float(std::max(BaseWidth, BaseHeight)))));
	Mips = inDesc.MipLevels <= 0 ? fullChain : std::min(inDesc.MipLevels, fullChain);
	TexelBytes = BytesPerTexel(Format);
	Levels.resize(usize(Mips));
	for (int m = 0; m < Mips; ++m)
	{
		Levels[usize(m)].assign(usize(Width(m)) * Height(m) * Layers * TexelBytes, 0);
	}
	if (cr::IsDepthFormat(Format)) // cleared depth reads as far
	{
		for (auto& level : Levels)
		{
			for (usize i = 0; i < level.size(); i += 4)
			{
				const float one = 1.0f;
				std::memcpy(&level[i], &one, 4);
			}
		}
	}
	return true;
}

glm::vec4 SwTexture::Fetch(int inMip, int inLayer, int inX, int inY) const
{
	const u8* p = Texel(inMip, inLayer, inX, inY);
	auto f32 = [&](int inI)
	{
		float v;
		std::memcpy(&v, p + 4 * inI, 4);
		return v;
	};
	auto f16 = [&](int inI)
	{
		u16 h;
		std::memcpy(&h, p + 2 * inI, 2);
		return glm::unpackHalf1x16(h);
	};
	switch (Format)
	{
	case Format::eR8:
		return {p[0] / 255.0f, 0, 0, 1};
	case Format::eR_G8:
		return {p[0] / 255.0f, p[1] / 255.0f, 0, 1};
	case Format::eRGB_A8:
		return glm::vec4(p[0], p[1], p[2], p[3]) / 255.0f;
	case Format::eRGB_A8_S_RGB:
	{
		const auto& lut = SrgbToLinearTable();
		return {lut[p[0]], lut[p[1]], lut[p[2]], p[3] / 255.0f};
	}
	case Format::eR16_F:
		return {f16(0), 0, 0, 1};
	case Format::eR_G16_F:
		return {f16(0), f16(1), 0, 1};
	case Format::eRGB_A16_F:
		return {f16(0), f16(1), f16(2), f16(3)};
	case Format::eR32_F:
	case Format::eDEPTH32_F:
	case Format::eDEPTH24_STENCIL8:
		return {f32(0), 0, 0, 1};
	case Format::eR_G32_F:
		return {f32(0), f32(1), 0, 1};
	case Format::eRGB_A32_F:
		return {f32(0), f32(1), f32(2), f32(3)};
	case Format::eR32_UI:
	{
		u32 u;
		std::memcpy(&u, p, 4);
		return {float(u), 0, 0, 1};
	}
	case Format::eUNKNOWN:
		break;
	}
	return {0, 0, 0, 1};
}

void SwTexture::Store(int inMip, int inLayer, int inX, int inY, const glm::vec4& inV)
{
	u8* p = Texel(inMip, inLayer, inX, inY);
	auto f32 = [&](int inI, float inValue) { std::memcpy(p + 4 * inI, &inValue, 4); };
	auto f16 = [&](int inI, float inValue)
	{
		u16 h = glm::packHalf1x16(inValue);
		std::memcpy(p + 2 * inI, &h, 2);
	};
	switch (Format)
	{
	case Format::eR8:
		p[0] = ToUnorm8(inV.x);
		break;
	case Format::eR_G8:
		p[0] = ToUnorm8(inV.x), p[1] = ToUnorm8(inV.y);
		break;
	case Format::eRGB_A8:
		for (int i = 0; i < 4; ++i)
		{
			p[i] = ToUnorm8(inV[i]);
		}
		break;
	case Format::eRGB_A8_S_RGB:
		for (int i = 0; i < 3; ++i)
		{
			p[i] = ToUnorm8(LinearToSrgb(inV[i]));
		}
		p[3] = ToUnorm8(inV.w);
		break;
	case Format::eR16_F:
		f16(0, inV.x);
		break;
	case Format::eR_G16_F:
		f16(0, inV.x), f16(1, inV.y);
		break;
	case Format::eRGB_A16_F:
		for (int i = 0; i < 4; ++i)
		{
			f16(i, inV[i]);
		}
		break;
	case Format::eR32_F:
	case Format::eDEPTH32_F:
	case Format::eDEPTH24_STENCIL8:
		f32(0, inV.x);
		break;
	case Format::eR_G32_F:
		f32(0, inV.x), f32(1, inV.y);
		break;
	case Format::eRGB_A32_F:
		for (int i = 0; i < 4; ++i)
		{
			f32(i, inV[i]);
		}
		break;
	case Format::eR32_UI:
	{
		u32 u = u32(std::max(inV.x, 0.0f));
		std::memcpy(p, &u, 4);
		break;
	}
	case Format::eUNKNOWN:
		break;
	}
}

void SwTexture::GenerateMips()
{
	// 2x2 box filter in linear space (Fetch/Store decode and encode sRGB).
	for (int m = 1; m < Mips; ++m)
	{
		for (int layer = 0; layer < Layers; ++layer)
		{
			for (int y = 0; y < Height(m); ++y)
			{
				for (int x = 0; x < Width(m); ++x)
				{
					const int sx = std::min(2 * x + 1, Width(m - 1) - 1), sy = std::min(2 * y + 1, Height(m - 1) - 1);
					glm::vec4 sum = Fetch(m - 1, layer, 2 * x, 2 * y) + Fetch(m - 1, layer, sx, 2 * y)
					                + Fetch(m - 1, layer, 2 * x, sy) + Fetch(m - 1, layer, sx, sy);
					Store(m, layer, x, y, sum * 0.25f);
				}
			}
		}
	}
}

glm::vec4 SampleLod(const SwTexture& inTex, const SwSampler& inSampler, glm::vec2 inUv, int inLayer, float inLod)
{
	return SampleAtLambda(inTex, inSampler, inUv, std::clamp(inLayer, 0, inTex.Layers - 1), inLod);
}

glm::vec4 SampleGrad(const SwTexture& inTex,
                     const SwSampler& inSampler,
                     glm::vec2 inUv,
                     int inLayer,
                     glm::vec2 inDdx,
                     glm::vec2 inDdy,
                     float inLodBias)
{
	inLayer = std::clamp(inLayer, 0, inTex.Layers - 1);
	const glm::vec2 size(float(inTex.BaseWidth), float(inTex.BaseHeight));
	const float px = glm::length(inDdx * size), py = glm::length(inDdy * size);
	const float pMax = std::max(px, py), pMin = std::min(px, py);
	const float maxAniso = inSampler.Desc.MaxAnisotropy;
	if (maxAniso > 1.0f && inTex.Mips > 1 && inSampler.Desc.Mipmaps && pMin > 0.0f && pMax > pMin)
	{
		// EXT_texture_filter_anisotropic reference: N probes along the major axis.
		const int n = int(std::min(std::ceil(pMax / pMin), maxAniso));
		const float lambda = std::log2(pMax / float(n)) + inLodBias;
		const glm::vec2 axis = px > py ? inDdx : inDdy;
		glm::vec4 sum(0.0f);
		for (int i = 1; i <= n; ++i)
		{
			sum += SampleAtLambda(inTex, inSampler, inUv + axis * (float(i) / float(n + 1) - 0.5f), inLayer, lambda);
		}
		return sum / float(n);
	}
	return SampleAtLambda(inTex, inSampler, inUv, inLayer, std::log2(pMax) + inLodBias);
}

float SampleCompare(const SwTexture& inTex,
                    const SwSampler& inSampler,
                    glm::vec2 inUv,
                    int inLayer,
                    float inReference,
                    glm::vec2 inDdx,
                    glm::vec2 inDdy,
                    bool inExplicitLod,
                    float inLod)
{
	inLayer = std::clamp(inLayer, 0, inTex.Layers - 1);
	// GL clamps the reference to [0, 1] only for fixed-point depth formats.
	if (inTex.Format == Format::eDEPTH24_STENCIL8)
	{
		inReference = std::clamp(inReference, 0.0f, 1.0f);
	}
	float lambda = inLod;
	if (!inExplicitLod)
	{
		const glm::vec2 size(float(inTex.BaseWidth), float(inTex.BaseHeight));
		lambda = std::log2(std::max(glm::length(inDdx * size), glm::length(inDdy * size)));
	}
	const cr::SamplerDesc& d = inSampler.Desc;
	if (!(lambda > 0.0f) || !d.Mipmaps || inTex.Mips == 1)
	{
		return CompareLevel(inTex, inSampler, inUv, inLayer, 0, lambda > 0.0f ? d.MinFilter : d.MagFilter, inReference);
	}
	const int level = std::clamp(int(std::lround(lambda)), 0,
	                             inTex.Mips - 1); // shadow mips: nearest level
	return CompareLevel(inTex, inSampler, inUv, inLayer, level, d.MinFilter, inReference);
}

glm::vec4 SampleCube(const SwTexture& inTex, const glm::vec3& inDirection, float inLod)
{
	const float level = std::clamp(inLod, 0.0f, float(inTex.Mips - 1));
	const int mip = int(level);
	auto sample = [&](int inM)
	{
		return cr::SampleCubeBilinear<glm::vec4>(inDirection,
		                                         inTex.Width(inM),
		                                         [&](int inFace, int inX, int inY)
		                                         { return inTex.Fetch(inM, inFace, inX, inY); });
	};
	const float t = level - float(mip);
	return t > 0.0f ? sample(mip) * (1.0f - t) + sample(mip + 1) * t : sample(mip);
}

} // namespace sw
