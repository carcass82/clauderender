#pragma once

// Filament's standard material model (https://google.github.io/filament/Filament.md.html), for the
// CPU and CUDA: Lambert diffuse, GGX specular with height-correlated Smith visibility, Schlick
// Fresnel, and compensation for the energy single-scattering GGX loses. Directions are unit vectors
// pointing away from the surface. "Roughness" is the perceptual one of the material, "alpha" its
// square. shaders/glsl/brdf.glsl and shaders/hlsl/pathtrace.hlsl port this: change them together.

#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

inline constexpr f32 kMIN_ROUGHNESS = 0.045f; // smoother surfaces break down in 32 bit floats
// The DFG table is kDFG_SIZE^2 entries: x = N.V, y = roughness, the first and last at 0 and 1.
inline constexpr i32 kDFG_SIZE = 64;

CR_HD inline f32 RoughnessToAlpha(f32 inRoughness)
{
	const f32 r = cr::Clamp(inRoughness, f32(kMIN_ROUGHNESS), 1.0f);
	return r * r;
}

// GGX (Trowbridge-Reitz) distribution of microfacet normals.
CR_HD inline f32 GgxD(f32 inNoH, f32 inAlpha)
{
	const f32 a = inNoH * inAlpha;
	const f32 k = inAlpha / (1.0f - inNoH * inNoH + a * a);
	return k * k * cr::kONE_OVER_PI;
}

// Height-correlated Smith visibility: G2 / (4 N.V N.L).
CR_HD inline f32 SmithGgxVisibility(f32 inNoV, f32 inNoL, f32 inAlpha)
{
	const f32 a2 = inAlpha * inAlpha;
	const f32 lambdaV = inNoL * cr::Sqrt((inNoV - a2 * inNoV) * inNoV + a2);
	const f32 lambdaL = inNoV * cr::Sqrt((inNoL - a2 * inNoL) * inNoL + a2);
	return 0.5f / (lambdaV + lambdaL);
}

// Smith masking of one direction.
CR_HD inline f32 SmithGgxG1(f32 inNoV, f32 inAlpha)
{
	const f32 a2 = inAlpha * inAlpha;
	return 2.0f * inNoV / (inNoV + cr::Sqrt(a2 + (1.0f - a2) * inNoV * inNoV));
}

// (1 - cos)^5, the shape of Schlick's Fresnel approximation.
CR_HD inline f32 SchlickWeight(f32 inCos)
{
	const f32 m = cr::Clamp(1.0f - inCos, 0.0f, 1.0f);
	return m * m * m * m * m;
}

CR_HD inline cr::Float3 FresnelSchlick(f32 inVoH, const cr::Float3& inF0, f32 inF90)
{
	return inF0 + (cr::Float3(inF90) - inF0) * SchlickWeight(inVoH);
}

// A microfacet normal visible from inV, both in a frame with the surface normal along +Z
// (Dupuy and Benyoub, "Sampling Visible GGX Normals with Spherical Caps", 2023).
CR_HD inline cr::Float3 SampleGgxVisibleNormal(const cr::Float3& inV, f32 inAlpha, const cr::Float2& inU)
{
	const cr::Float3 v = cr::Normalize(cr::Float3(inV.x * inAlpha, inV.y * inAlpha, inV.z));
	const f32 phi = cr::kTWO_PI * inU.x;
	const f32 z = (1.0f - inU.y) * (1.0f + v.z) - v.z;
	const f32 sinTheta = cr::Sqrt(cr::Clamp(1.0f - z * z, 0.0f, 1.0f));
	const cr::Float3 h = cr::Float3(sinTheta * cr::Cos(phi), sinTheta * cr::Sin(phi), z) + v;
	return cr::Normalize(cr::Float3(h.x * inAlpha, h.y * inAlpha, h.z));
}

// Density over directions l of reflecting V about such a normal. inNoH is that of l's half vector.
// It integrates to 1 over the whole sphere: some reflections end up below the surface.
CR_HD inline f32 GgxReflectionPdf(f32 inNoV, f32 inNoH, f32 inAlpha)
{
	if (inNoH <= 0.0f)
	{
		return 0.0f;
	}
	const f32 a2 = inAlpha * inAlpha;
	return GgxD(inNoH, inAlpha) / (2.0f * (inNoV + cr::Sqrt(a2 + (1.0f - a2) * inNoV * inNoV))); // D G1 / (4 N.V)
}

// Bilinear lookup in the DFG table. In a result, x is the part of the specular lobe's albedo that
// Schlick's weight selects and y the whole albedo without Fresnel. As a texture, the table is read at
// uv = (value * (kDFG_SIZE - 1) + 0.5) / kDFG_SIZE.
CR_HD inline cr::Float2 SampleDfg(const cr::Float2* inTable, f32 inNoV, f32 inRoughness)
{
	const f32 x = cr::Clamp(inNoV, 0.0f, 1.0f) * f32(kDFG_SIZE - 1);
	const f32 y = cr::Clamp(inRoughness, 0.0f, 1.0f) * f32(kDFG_SIZE - 1);
	const i32 x0 = i32(x), y0 = i32(y);
	const i32 x1 = cr::Min(x0 + 1, kDFG_SIZE - 1), y1 = cr::Min(y0 + 1, kDFG_SIZE - 1);
	const f32 tx = x - f32(x0), ty = y - f32(y0);
	const cr::Float2 low = inTable[y0 * kDFG_SIZE + x0] * (1.0f - tx) + inTable[y0 * kDFG_SIZE + x1] * tx;
	const cr::Float2 high = inTable[y1 * kDFG_SIZE + x0] * (1.0f - tx) + inTable[y1 * kDFG_SIZE + x1] * tx;
	return low * (1.0f - ty) + high * ty;
}

// A material at a surface point seen from one direction.
struct Brdf
{
	cr::Float3 DiffuseColor{0.0f};
	cr::Float3 F0{0.0f}; // specular reflectance seen head on
	f32 F90 = 0.0f;      // and at grazing angles
	f32 Alpha = 1.0f;
	cr::Float3 EnergyCompensation{1.0f}; // scales the specular lobe
	cr::Float3 SpecularAlbedo{0.0f};     // how much that lobe reflects of uniform light
};

CR_HD inline Brdf MakeBrdf(const cr::Float3& inBaseColor, f32 inMetallic, f32 inRoughness, f32 inReflectance, const cr::Float2* inDfg, f32 inNoV)
{
	Brdf b;
	b.DiffuseColor = inBaseColor * (1.0f - inMetallic);
	b.F0 = cr::Float3(0.16f * inReflectance * inReflectance * (1.0f - inMetallic)) + inBaseColor * inMetallic;
	b.F90 = cr::Clamp(cr::Dot(b.F0, cr::Float3(50.0f * 0.33f)), 0.0f, 1.0f); // no highlight when F0 is 0
	b.Alpha = RoughnessToAlpha(inRoughness);
	const cr::Float2 dfg = SampleDfg(inDfg, inNoV, cr::Clamp(inRoughness, f32(kMIN_ROUGHNESS), 1.0f));
	b.EnergyCompensation = cr::Float3(1.0f) + b.F0 * (1.0f / dfg.y - 1.0f);
	b.SpecularAlbedo = (b.F0 * (dfg.y - dfg.x) + cr::Float3(b.F90 * dfg.x)) * b.EnergyCompensation;
	return b;
}

// The BRDF value (without the cosine) for light from inL seen from inV; 0 for light from below. N.V is
// clamped: smooth shading can turn a visible point's normal slightly away from the viewer.
CR_HD inline cr::Float3 BrdfEval(const Brdf& inBrdf, const cr::Float3& inN, const cr::Float3& inV, const cr::Float3& inL)
{
	const f32 noV = cr::Clamp(cr::Dot(inN, inV), 1e-4f, 1.0f);
	const f32 noL = cr::Dot(inN, inL);
	if (noL <= 0.0f)
	{
		return cr::Float3(0.0f);
	}
	const cr::Float3 h = cr::Normalize(inV + inL);
	const f32 noH = cr::Clamp(cr::Dot(inN, h), 0.0f, 1.0f);
	const f32 voH = cr::Clamp(cr::Dot(inV, h), 0.0f, 1.0f);
	const cr::Float3 specular = FresnelSchlick(voH, inBrdf.F0, inBrdf.F90) * (GgxD(noH, inBrdf.Alpha) * SmithGgxVisibility(noV, noL, inBrdf.Alpha));
	return inBrdf.DiffuseColor * cr::kONE_OVER_PI + specular * inBrdf.EnergyCompensation;
}

} // namespace cr
