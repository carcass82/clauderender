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
	i32 BaseWidth = 1, BaseHeight = 1, Layers = 1, Mips = 1;
	i32 TexelBytes = 4;
	// levels[mip] holds all layers: layer-major, rows bottom (v = 0) first. Depth formats are floats.
	cr::Array<cr::Array<u8>> Levels;

	bool Create(const cr::TextureDesc& inDesc);
	i32 Width(i32 inMip) const { return cr::Max(BaseWidth >> inMip, 1); }
	i32 Height(i32 inMip) const { return cr::Max(BaseHeight >> inMip, 1); }
	u8* Texel(i32 inMip, i32 inLayer, i32 inX, i32 inY)
	{
		return Levels[inMip].data() + ((usize(inLayer) * Height(inMip) + inY) * Width(inMip) + inX) * TexelBytes;
	}
	const u8* Texel(i32 inMip, i32 inLayer, i32 inX, i32 inY) const { return const_cast<SwTexture*>(this)->Texel(inMip, inLayer, inX, inY); }

	cr::Float4 Fetch(i32 inMip, i32 inLayer, i32 inX, i32 inY) const;                // decoded (sRGB -> linear)
	void Store(i32 inMip, i32 inLayer, i32 inX, i32 inY, const cr::Float4& inValue); // encoded (linear -> sRGB)
	void GenerateMips();
};

i32 BytesPerTexel(cr::PixelFormat inFormat);

// Implicit LOD from the screen-space derivatives of the coordinates (texels/pixel), with
// anisotropic filtering when the sampler asks for it. `lodBias` adds to the computed level.
cr::Float4 SampleGrad(
	const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, i32 inLayer, cr::Float2 inDdx, cr::Float2 inDdy, f32 inLodBias = 0.0f);
cr::Float4 SampleLod(const SwTexture& inTex, const SwSampler& inSampler, cr::Float2 inUv, i32 inLayer, f32 inLod);
// samplerCube with an explicit LOD: trilinear, seamless across faces.
cr::Float4 SampleCube(const SwTexture& inTex, const cr::Float3& inDirection, f32 inLod);
// Depth comparison (sampler2DShadow): fraction of the filtered texels that pass.
f32 SampleCompare(const SwTexture& inTex,
                  const SwSampler& inSampler,
                  cr::Float2 inUv,
                  i32 inLayer,
                  f32 inReference,
                  cr::Float2 inDdx,
                  cr::Float2 inDdy,
                  bool inExplicitLod,
                  f32 inLod);

} // namespace sw
