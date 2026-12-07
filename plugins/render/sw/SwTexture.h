#pragma once

// Textures and sampling for the software rasterizer, following OpenGL rules
// (texel row 0 is v = 0, linear filtering in linear space for sRGB textures).

#include <cr/GpuTypes.h>
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Math.h>
#include <cr/base/MathTypes.h>

namespace sw
{

struct SwSampler
{
	cr::SamplerDesc Desc;
};

struct SwTexture
{
	cr::TextureType Type = cr::TextureType::eTEX2_D;
	cr::PixelFormat Format = cr::PixelFormat::eRGB_A8;
	int BaseWidth = 1, BaseHeight = 1, Layers = 1, Mips = 1;
	int TexelBytes = 4;
	// levels[mip] holds all layers: layer-major, rows bottom (v = 0) first. Depth formats are floats.
	cr::Array<cr::Array<u8>> Levels;

	bool Create(const cr::TextureDesc& inDesc);
	int Width(int inMip) const { return cr::Max(BaseWidth >> inMip, 1); }
	int Height(int inMip) const { return cr::Max(BaseHeight >> inMip, 1); }
	u8* Texel(int inMip, int inLayer, int inX, int inY)
	{
		return Levels[inMip].data() + ((usize(inLayer) * Height(inMip) + inY) * Width(inMip) + inX) * TexelBytes;
	}
	const u8* Texel(int inMip, int inLayer, int inX, int inY) const { return const_cast<SwTexture*>(this)->Texel(inMip, inLayer, inX, inY); }

	cr::Float4 Fetch(int inMip, int inLayer, int inX, int inY) const;                // decoded (sRGB -> linear)
	void Store(int inMip, int inLayer, int inX, int inY, const cr::Float4& inValue); // encoded (linear -> sRGB)
	void GenerateMips();
};

int BytesPerTexel(cr::PixelFormat inFormat);

// Implicit LOD from the screen-space derivatives of the coordinates (texels/pixel), with
// anisotropic filtering when the sampler asks for it. `lodBias` adds to the computed level.
cr::Float4 SampleGrad(
	const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, int inLayer, cr::Float2 inDdx, cr::Float2 inDdy, float inLodBias = 0.0f);
cr::Float4 SampleLod(const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, int inLayer, float inLod);
// samplerCube with an explicit LOD: trilinear, seamless across faces.
cr::Float4 SampleCube(const SwTexture& inTex, const cr::Float3& inDirection, float inLod);
// Depth comparison (sampler2DShadow): fraction of the filtered texels that pass.
float SampleCompare(const SwTexture& inTex,
                    const SwSampler& inSampler,
                    cr::Float2 inUv,
                    int inLayer,
                    float inReference,
                    cr::Float2 inDdx,
                    cr::Float2 inDdy,
                    bool inExplicitLod,
                    float inLod);

} // namespace sw
