#include "SwTexture.h"

#include <cr/CubeMap.h>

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
	static const std::array<float, 256> table = []
	{
		std::array<float, 256> t{};
		for (int i = 0; i < 256; ++i)
		{
			float c = float(i) / 255.0f;
			t[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
		}
		return t;
	}();
	return table;
}

float LinearToSrgb(float c)
{
	c = std::clamp(c, 0.0f, 1.0f);
	return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

uint8_t ToUnorm8(float v)
{
	return uint8_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

// Texel index after the address mode, or -1 for the border.
int WrapIndex(int i, int size, AddressMode mode)
{
	switch (mode)
	{
	case AddressMode::Repeat:
		return ((i % size) + size) % size;
	case AddressMode::ClampToEdge:
		return std::clamp(i, 0, size - 1);
	case AddressMode::ClampToBorder:
		return i < 0 || i >= size ? -1 : i;
	case AddressMode::MirroredRepeat:
	{
		int period = 2 * size;
		int m = ((i % period) + period) % period;
		return m < size ? m : period - 1 - m;
	}
	}
	return 0;
}

glm::vec4 TexelOrBorder(const SwTexture& tex, const SwSampler& s, int mip, int layer, int x, int y)
{
	x = WrapIndex(x, tex.Width(mip), s.desc.address);
	y = WrapIndex(y, tex.Height(mip), s.desc.address);
	if (x < 0 || y < 0)
	{
		return s.desc.borderColor;
	}
	return tex.Fetch(mip, layer, x, y);
}

glm::vec4 FilterLevel(
	const SwTexture& tex, const SwSampler& s, glm::vec2 uv, int layer, int mip, Filter filter)
{
	const float u = uv.x * float(tex.Width(mip)), v = uv.y * float(tex.Height(mip));
	if (filter == Filter::Nearest)
	{
		return TexelOrBorder(tex, s, mip, layer, int(std::floor(u)), int(std::floor(v)));
	}
	const float x = u - 0.5f, y = v - 0.5f;
	const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
	const float fx = x - float(x0), fy = y - float(y0);
	glm::vec4 a = TexelOrBorder(tex, s, mip, layer, x0, y0),
			  b = TexelOrBorder(tex, s, mip, layer, x0 + 1, y0);
	glm::vec4 c = TexelOrBorder(tex, s, mip, layer, x0, y0 + 1),
			  d = TexelOrBorder(tex, s, mip, layer, x0 + 1, y0 + 1);
	return glm::mix(glm::mix(a, b, fx), glm::mix(c, d, fx), fy);
}

// GL level selection for level of detail `lambda` (texture minification when > c).
glm::vec4 SampleAtLambda(
	const SwTexture& tex, const SwSampler& s, glm::vec2 uv, int layer, float lambda)
{
	const cr::SamplerDesc& d = s.desc;
	const bool mipmapped = d.mipmaps && tex.mips > 1;
	const float c = d.magFilter == Filter::Linear && d.minFilter == Filter::Nearest && d.mipmaps
	                    ? 0.5f
	                    : 0.0f;
	if (!(lambda > c))
	{
		return FilterLevel(tex, s, uv, layer, 0, d.magFilter);
	}
	if (!mipmapped)
	{
		return FilterLevel(tex, s, uv, layer, 0, d.minFilter);
	}
	const float maxLevel = float(tex.mips - 1);
	if (d.minFilter == Filter::Nearest)
	{ // NEAREST_MIPMAP_NEAREST
		int level = lambda <= 0.5f ? 0 : int(std::ceil(lambda + 0.5f)) - 1;
		return FilterLevel(tex, s, uv, layer, std::min(level, tex.mips - 1), Filter::Nearest);
	}
	// LINEAR_MIPMAP_LINEAR
	if (lambda >= maxLevel)
	{
		return FilterLevel(tex, s, uv, layer, tex.mips - 1, Filter::Linear);
	}
	const int level = int(std::floor(lambda));
	const float t = lambda - float(level);
	glm::vec4 a = FilterLevel(tex, s, uv, layer, level, Filter::Linear);
	if (t == 0.0f)
	{
		return a;
	}
	return glm::mix(a, FilterLevel(tex, s, uv, layer, level + 1, Filter::Linear), t);
}

bool Compare(cr::CompareOp op, float reference, float texel)
{
	switch (op)
	{
	case cr::CompareOp::Never:
		return false;
	case cr::CompareOp::Less:
		return reference < texel;
	case cr::CompareOp::LessEqual:
		return reference <= texel;
	case cr::CompareOp::Equal:
		return reference == texel;
	case cr::CompareOp::GreaterEqual:
		return reference >= texel;
	case cr::CompareOp::Greater:
		return reference > texel;
	case cr::CompareOp::NotEqual:
		return reference != texel;
	case cr::CompareOp::Always:
		return true;
	}
	return false;
}

float CompareTexel(
	const SwTexture& tex, const SwSampler& s, int mip, int layer, int x, int y, float reference)
{
	return Compare(s.desc.compareOp, reference, TexelOrBorder(tex, s, mip, layer, x, y).x) ? 1.0f
	                                                                                       : 0.0f;
}

float CompareLevel(const SwTexture& tex,
                   const SwSampler& s,
                   glm::vec2 uv,
                   int layer,
                   int mip,
                   Filter filter,
                   float reference)
{
	const float u = uv.x * float(tex.Width(mip)), v = uv.y * float(tex.Height(mip));
	if (filter == Filter::Nearest)
	{
		return CompareTexel(tex, s, mip, layer, int(std::floor(u)), int(std::floor(v)), reference);
	}
	const float x = u - 0.5f, y = v - 0.5f;
	const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
	const float fx = x - float(x0), fy = y - float(y0);
	float a = CompareTexel(tex, s, mip, layer, x0, y0, reference);
	float b = CompareTexel(tex, s, mip, layer, x0 + 1, y0, reference);
	float c = CompareTexel(tex, s, mip, layer, x0, y0 + 1, reference);
	float d = CompareTexel(tex, s, mip, layer, x0 + 1, y0 + 1, reference);
	return glm::mix(glm::mix(a, b, fx), glm::mix(c, d, fx), fy);
}

} // namespace

int BytesPerTexel(Format format)
{
	switch (format)
	{
	case Format::R8:
		return 1;
	case Format::RG8:
		return 2;
	case Format::R16F:
		return 2;
	case Format::RG16F:
		return 4;
	case Format::RGBA16F:
		return 8;
	case Format::RG32F:
		return 8;
	case Format::RGBA32F:
		return 16;
	default:
		return 4; // RGBA8, sRGB, R32F, R32UI, depth (stored as float)
	}
}

bool SwTexture::Create(const cr::TextureDesc& desc)
{
	if (desc.format == Format::Unknown || desc.width <= 0 || desc.height <= 0)
	{
		return false;
	}
	type = desc.type;
	format = desc.format;
	width = desc.width;
	height = desc.height;
	layers = type == cr::TextureType::Cube ? 6 : std::max(desc.layers, 1);
	const int fullChain = 1 + int(std::floor(std::log2(float(std::max(width, height)))));
	mips = desc.mipLevels <= 0 ? fullChain : std::min(desc.mipLevels, fullChain);
	bytesPerTexel = BytesPerTexel(format);
	levels.resize(size_t(mips));
	for (int m = 0; m < mips; ++m)
	{
		levels[size_t(m)].assign(size_t(Width(m)) * Height(m) * layers * bytesPerTexel, 0);
	}
	if (cr::IsDepthFormat(format)) // cleared depth reads as far
	{
		for (auto& level : levels)
		{
			for (size_t i = 0; i < level.size(); i += 4)
			{
				const float one = 1.0f;
				std::memcpy(&level[i], &one, 4);
			}
		}
	}
	return true;
}

glm::vec4 SwTexture::Fetch(int mip, int layer, int x, int y) const
{
	const uint8_t* p = Texel(mip, layer, x, y);
	auto f32 = [&](int i)
	{
		float v;
		std::memcpy(&v, p + 4 * i, 4);
		return v;
	};
	auto f16 = [&](int i)
	{
		uint16_t h;
		std::memcpy(&h, p + 2 * i, 2);
		return glm::unpackHalf1x16(h);
	};
	switch (format)
	{
	case Format::R8:
		return {p[0] / 255.0f, 0, 0, 1};
	case Format::RG8:
		return {p[0] / 255.0f, p[1] / 255.0f, 0, 1};
	case Format::RGBA8:
		return glm::vec4(p[0], p[1], p[2], p[3]) / 255.0f;
	case Format::RGBA8_sRGB:
	{
		const auto& lut = SrgbToLinearTable();
		return {lut[p[0]], lut[p[1]], lut[p[2]], p[3] / 255.0f};
	}
	case Format::R16F:
		return {f16(0), 0, 0, 1};
	case Format::RG16F:
		return {f16(0), f16(1), 0, 1};
	case Format::RGBA16F:
		return {f16(0), f16(1), f16(2), f16(3)};
	case Format::R32F:
	case Format::Depth32F:
	case Format::Depth24Stencil8:
		return {f32(0), 0, 0, 1};
	case Format::RG32F:
		return {f32(0), f32(1), 0, 1};
	case Format::RGBA32F:
		return {f32(0), f32(1), f32(2), f32(3)};
	case Format::R32UI:
	{
		uint32_t u;
		std::memcpy(&u, p, 4);
		return {float(u), 0, 0, 1};
	}
	case Format::Unknown:
		break;
	}
	return {0, 0, 0, 1};
}

void SwTexture::Store(int mip, int layer, int x, int y, const glm::vec4& v)
{
	uint8_t* p = Texel(mip, layer, x, y);
	auto f32 = [&](int i, float value) { std::memcpy(p + 4 * i, &value, 4); };
	auto f16 = [&](int i, float value)
	{
		uint16_t h = glm::packHalf1x16(value);
		std::memcpy(p + 2 * i, &h, 2);
	};
	switch (format)
	{
	case Format::R8:
		p[0] = ToUnorm8(v.x);
		break;
	case Format::RG8:
		p[0] = ToUnorm8(v.x), p[1] = ToUnorm8(v.y);
		break;
	case Format::RGBA8:
		for (int i = 0; i < 4; ++i)
		{
			p[i] = ToUnorm8(v[i]);
		}
		break;
	case Format::RGBA8_sRGB:
		for (int i = 0; i < 3; ++i)
		{
			p[i] = ToUnorm8(LinearToSrgb(v[i]));
		}
		p[3] = ToUnorm8(v.w);
		break;
	case Format::R16F:
		f16(0, v.x);
		break;
	case Format::RG16F:
		f16(0, v.x), f16(1, v.y);
		break;
	case Format::RGBA16F:
		for (int i = 0; i < 4; ++i)
		{
			f16(i, v[i]);
		}
		break;
	case Format::R32F:
	case Format::Depth32F:
	case Format::Depth24Stencil8:
		f32(0, v.x);
		break;
	case Format::RG32F:
		f32(0, v.x), f32(1, v.y);
		break;
	case Format::RGBA32F:
		for (int i = 0; i < 4; ++i)
		{
			f32(i, v[i]);
		}
		break;
	case Format::R32UI:
	{
		uint32_t u = uint32_t(std::max(v.x, 0.0f));
		std::memcpy(p, &u, 4);
		break;
	}
	case Format::Unknown:
		break;
	}
}

void SwTexture::GenerateMips()
{
	// 2x2 box filter in linear space (Fetch/Store decode and encode sRGB).
	for (int m = 1; m < mips; ++m)
	{
		for (int layer = 0; layer < layers; ++layer)
		{
			for (int y = 0; y < Height(m); ++y)
			{
				for (int x = 0; x < Width(m); ++x)
				{
					const int sx = std::min(2 * x + 1, Width(m - 1) - 1),
							  sy = std::min(2 * y + 1, Height(m - 1) - 1);
					glm::vec4 sum = Fetch(m - 1, layer, 2 * x, 2 * y)
					                + Fetch(m - 1, layer, sx, 2 * y)
					                + Fetch(m - 1, layer, 2 * x, sy) + Fetch(m - 1, layer, sx, sy);
					Store(m, layer, x, y, sum * 0.25f);
				}
			}
		}
	}
}

glm::vec4 SampleLod(
	const SwTexture& tex, const SwSampler& sampler, glm::vec2 uv, int layer, float lod)
{
	return SampleAtLambda(tex, sampler, uv, std::clamp(layer, 0, tex.layers - 1), lod);
}

glm::vec4 SampleGrad(const SwTexture& tex,
                     const SwSampler& sampler,
                     glm::vec2 uv,
                     int layer,
                     glm::vec2 ddx,
                     glm::vec2 ddy,
                     float lodBias)
{
	layer = std::clamp(layer, 0, tex.layers - 1);
	const glm::vec2 size(float(tex.width), float(tex.height));
	const float px = glm::length(ddx * size), py = glm::length(ddy * size);
	const float pMax = std::max(px, py), pMin = std::min(px, py);
	const float maxAniso = sampler.desc.maxAnisotropy;
	if (maxAniso > 1.0f && tex.mips > 1 && sampler.desc.mipmaps && pMin > 0.0f && pMax > pMin)
	{
		// EXT_texture_filter_anisotropic reference: N probes along the major axis.
		const int n = int(std::min(std::ceil(pMax / pMin), maxAniso));
		const float lambda = std::log2(pMax / float(n)) + lodBias;
		const glm::vec2 axis = px > py ? ddx : ddy;
		glm::vec4 sum(0.0f);
		for (int i = 1; i <= n; ++i)
		{
			sum += SampleAtLambda(tex,
			                      sampler,
			                      uv + axis * (float(i) / float(n + 1) - 0.5f),
			                      layer,
			                      lambda);
		}
		return sum / float(n);
	}
	return SampleAtLambda(tex, sampler, uv, layer, std::log2(pMax) + lodBias);
}

float SampleCompare(const SwTexture& tex,
                    const SwSampler& sampler,
                    glm::vec2 uv,
                    int layer,
                    float reference,
                    glm::vec2 ddx,
                    glm::vec2 ddy,
                    bool explicitLod,
                    float lod)
{
	layer = std::clamp(layer, 0, tex.layers - 1);
	// GL clamps the reference to [0, 1] only for fixed-point depth formats.
	if (tex.format == Format::Depth24Stencil8)
	{
		reference = std::clamp(reference, 0.0f, 1.0f);
	}
	float lambda = lod;
	if (!explicitLod)
	{
		const glm::vec2 size(float(tex.width), float(tex.height));
		lambda = std::log2(std::max(glm::length(ddx * size), glm::length(ddy * size)));
	}
	const cr::SamplerDesc& d = sampler.desc;
	if (!(lambda > 0.0f) || !d.mipmaps || tex.mips == 1)
	{
		return CompareLevel(tex,
		                    sampler,
		                    uv,
		                    layer,
		                    0,
		                    lambda > 0.0f ? d.minFilter : d.magFilter,
		                    reference);
	}
	const int level = std::clamp(int(std::lround(lambda)),
	                             0,
	                             tex.mips - 1); // shadow mips: nearest level
	return CompareLevel(tex, sampler, uv, layer, level, d.minFilter, reference);
}

glm::vec4 SampleCube(const SwTexture& tex, const glm::vec3& direction, float lod)
{
	const float level = std::clamp(lod, 0.0f, float(tex.mips - 1));
	const int mip = int(level);
	auto sample = [&](int m)
	{
		return cr::SampleCubeBilinear<glm::vec4>(direction,
		                                         tex.Width(m),
		                                         [&](int face, int x, int y)
		                                         { return tex.Fetch(m, face, x, y); });
	};
	const float t = level - float(mip);
	return t > 0.0f ? sample(mip) * (1.0f - t) + sample(mip + 1) * t : sample(mip);
}

} // namespace sw
