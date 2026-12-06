#pragma once

// Textures and sampling for the software rasterizer, following OpenGL rules
// (texel row 0 is v = 0, linear filtering in linear space for sRGB textures).

#include <cr/GpuTypes.h>
#include <cr/Types.h>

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
	cr::SamplerDesc Desc;
};

struct SwTexture
{
	cr::TextureType Type = cr::TextureType::eTEX2_D;
	cr::Format Format = cr::Format::eRGB_A8;
	int BaseWidth = 1, BaseHeight = 1, Layers = 1, Mips = 1;
	int TexelBytes = 4;
	// levels[mip] holds all layers: layer-major, rows bottom (v = 0) first. Depth formats are floats.
	std::vector<std::vector<u8>> Levels;

	bool Create(const cr::TextureDesc& inDesc);
	int Width(int inMip) const { return std::max(BaseWidth >> inMip, 1); }
	int Height(int inMip) const { return std::max(BaseHeight >> inMip, 1); }
	u8* Texel(int inMip, int inLayer, int inX, int inY)
	{
		return Levels[inMip].data() + ((usize(inLayer) * Height(inMip) + inY) * Width(inMip) + inX) * TexelBytes;
	}
	const u8* Texel(int inMip, int inLayer, int inX, int inY) const
	{
		return const_cast<SwTexture*>(this)->Texel(inMip, inLayer, inX, inY);
	}

	glm::vec4 Fetch(int inMip, int inLayer, int inX, int inY) const;                // decoded (sRGB -> linear)
	void Store(int inMip, int inLayer, int inX, int inY, const glm::vec4& inValue); // encoded (linear -> sRGB)
	void GenerateMips();
};

int BytesPerTexel(cr::Format inFormat);

// Implicit LOD from the screen-space derivatives of the coordinates (texels/pixel), with
// anisotropic filtering when the sampler asks for it. `lodBias` adds to the computed level.
glm::vec4 SampleGrad(const SwTexture& inTex,
                     const SwSampler& inSampler,
                     glm::vec2 inUv,
                     int inLayer,
                     glm::vec2 inDdx,
                     glm::vec2 inDdy,
                     float inLodBias = 0.0f);
glm::vec4 SampleLod(const SwTexture& inTex, const SwSampler& inSampler, glm::vec2 inUv, int inLayer, float inLod);
// samplerCube with an explicit LOD: trilinear, seamless across faces.
glm::vec4 SampleCube(const SwTexture& inTex, const glm::vec3& inDirection, float inLod);
// Depth comparison (sampler2DShadow): fraction of the filtered texels that pass.
float SampleCompare(const SwTexture& inTex,
                    const SwSampler& inSampler,
                    glm::vec2 inUv,
                    int inLayer,
                    float inReference,
                    glm::vec2 inDdx,
                    glm::vec2 inDdy,
                    bool inExplicitLod,
                    float inLod);

} // namespace sw
