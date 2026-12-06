#pragma once

// Textures and sampling for the software rasterizer, following OpenGL rules
// (texel row 0 is v = 0, linear filtering in linear space for sRGB textures).

#include <cr/GpuTypes.h>

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sw
{

struct SwSampler
{
	cr::SamplerDesc desc;
};

struct SwTexture
{
	cr::TextureType type = cr::TextureType::Tex2D;
	cr::Format format = cr::Format::RGBA8;
	int width = 1, height = 1, layers = 1, mips = 1;
	int bytesPerTexel = 4;
	// levels[mip] holds all layers: layer-major, rows bottom (v = 0) first. Depth formats are floats.
	std::vector<std::vector<uint8_t>> levels;

	bool Create(const cr::TextureDesc& desc);
	int Width(int mip) const { return std::max(width >> mip, 1); }
	int Height(int mip) const { return std::max(height >> mip, 1); }
	uint8_t* Texel(int mip, int layer, int x, int y)
	{
		return levels[mip].data()
		       + ((size_t(layer) * Height(mip) + y) * Width(mip) + x) * bytesPerTexel;
	}
	const uint8_t* Texel(int mip, int layer, int x, int y) const
	{
		return const_cast<SwTexture*>(this)->Texel(mip, layer, x, y);
	}

	glm::vec4 Fetch(int mip, int layer, int x, int y) const; // decoded (sRGB -> linear)
	void Store(int mip, int layer, int x, int y, const glm::vec4& value); // encoded (linear -> sRGB)
	void GenerateMips();
};

int BytesPerTexel(cr::Format format);

// Implicit LOD from the screen-space derivatives of the coordinates (texels/pixel), with
// anisotropic filtering when the sampler asks for it. `lodBias` adds to the computed level.
glm::vec4 SampleGrad(const SwTexture& tex,
                     const SwSampler& sampler,
                     glm::vec2 uv,
                     int layer,
                     glm::vec2 ddx,
                     glm::vec2 ddy,
                     float lodBias = 0.0f);
glm::vec4 SampleLod(
	const SwTexture& tex, const SwSampler& sampler, glm::vec2 uv, int layer, float lod);
// samplerCube with an explicit LOD: trilinear, seamless across faces.
glm::vec4 SampleCube(const SwTexture& tex, const glm::vec3& direction, float lod);
// Depth comparison (sampler2DShadow): fraction of the filtered texels that pass.
float SampleCompare(const SwTexture& tex,
                    const SwSampler& sampler,
                    glm::vec2 uv,
                    int layer,
                    float reference,
                    glm::vec2 ddx,
                    glm::vec2 ddy,
                    bool explicitLod,
                    float lod);

} // namespace sw
