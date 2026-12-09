#pragma once

// The path tracing integrator, shared by the CPU (`swpt`) and CUDA (`cudapt`) kernels: both call
// ShadePixel() with the same data, so they run the same algorithm with the same random streams.
// Everything here is header-only and CR_HD (host + device). Scene preparation is in cr/PtScene.h.
//
// - one sample per pixel per call, accumulated by the caller;
// - emissive surfaces are found by BSDF sampling, delta lights (sun/point) by next-event estimation;
// - an environment cube map is also importance sampled, combined with BSDF sampling by multiple
//   importance sampling (power heuristic);
// - Filament's standard material (cr/Brdf.h), sampled as a mixture of a cosine and a GGX lobe;
// - Russian roulette after a few bounces.

#include "cr/Brdf.h"
#include "cr/BvhTraversal.h"
#include "cr/CubeMap.h"
#include "cr/EnvironmentSampling.h"
#include "cr/HostDevice.h"
#include "cr/Random.h"
#include "cr/Scene.h"
#include "cr/ToneMap.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

inline constexpr i32 kPT_MAX_BOUNCES = 64;
inline constexpr i32 kPT_ROULETTE_START = 3;

// Per-triangle shading data, indexed like the BVH input.
struct PtTriangle
{
	cr::Float3 N0, N1, N2; // world-space vertex normals
	cr::Float2 Uv0, Uv1, Uv2;
	cr::Float3 GeometricNormal;
	i32 Material = 0;
	cr::Float4 T0, T1, T2; // world-space vertex tangents, w = handedness (normal maps)
};

// The parts of cr::Material the path tracers use.
struct PtMaterial
{
	cr::Float3 BaseColor{0.8f}; // also the glass colour
	cr::Float3 Emissive{0.0f};
	f32 Metallic = 0.0f;
	f32 Roughness = 0.5f;
	f32 Reflectance = 0.5f;
	f32 AmbientOcclusion = 1.0f; // only shown by the debug views (the integrator lights by what it sees)
	f32 Opacity = 1.0f;
	bool Blend = false;      // partly see-through (opacity x texture alpha), else cut-out below 0.5
	f32 Transmission = 0.0f; // chance of the glass (smooth dielectric) event
	f32 Ior = 1.5f;
	i32 BaseColorTexture = -1;
	i32 MetallicRoughnessTexture = -1; // G roughness, B metallic, linear
	i32 EmissiveTexture = -1;
	i32 OcclusionTexture = -1; // R, linear
	i32 NormalTexture = -1;    // tangent space, linear
};

// RGBA8 texels, rows as in cr::Image.
struct PtTexture
{
	i32 Width = 0, Height = 0;
	const u8* Rgba = nullptr;
};

// Everything the integrator reads, as plain pointers (host or device memory).
struct PtSceneView
{
	BvhView Bvh;
	const PtTriangle* Triangles = nullptr;
	const PtMaterial* Materials = nullptr;
	const Light* Lights = nullptr;
	u32 LightCount = 0;
	const PtTexture* Textures = nullptr;     // indexed like Scene::images
	const f32* SrgbToLinear = nullptr;       // 256 entries
	const cr::Float2* Dfg = nullptr;         // cr/Brdf.h, kDFG_SIZE^2
	cr::Float3 Background{0.0f};             // environment radiance
	f32 Epsilon = 1e-4f;                     // ray offset, scaled to the scene size
	bool HasTranslucent = false;             // some surfaces are blended or cut out: shadow rays must look at what they hit
	const cr::Float3* Environment = nullptr; // cube map replacing `background` (cr/CubeMap.h)
	i32 EnvironmentSize = 0;
	f32 Exposure = 1.0f;
	f32 InvGamma = 1.0f / 2.2f;
	i32 ToneMapper = 0; // cr::ToneMapper
	const f32* EnvironmentCdf = nullptr; // importance sampling (cr/EnvironmentSampling.h)
	i32 EnvironmentRes = 0;
};

// Camera rays and image size for one accumulation run.
struct PtView
{
	cr::Float3 Position{0.0f}, Forward{0.0f}, Right{0.0f}, Up{0.0f};
	i32 Width = 0, Height = 0;
	i32 DebugMode = 0; // cr::DebugView: a change restarts the accumulation like a camera move
	bool operator==(const PtView&) const = default;
};

CR_HD inline f32 PtLuminance(const cr::Float3& inC)
{
	return cr::Dot(inC, cr::Float3(0.2126f, 0.7152f, 0.0722f));
}

CR_HD inline f32 PtMaxComponent(const cr::Float3& inC)
{
	return cr::Max(inC.x, cr::Max(inC.y, inC.z));
}

CR_HD inline cr::Float3 PtSky(const PtSceneView& inScene, const cr::Float3& inDirection)
{
	if (!inScene.Environment)
	{
		return inScene.Background;
	}
	const i32 size = inScene.EnvironmentSize;
	return SampleCubeBilinear<cr::Float3>(CubeFromWorld(inDirection),
	                                      size,
	                                      [&](i32 inFace, i32 inX, i32 inY)
	                                      { return inScene.Environment[(usize(inFace) * size + inY) * size + inX]; });
}

// Same tone map + gamma as shaders/glsl/forward.frag, so kernels can be compared.
CR_HD inline u32 PtToPixel(cr::Float3 inC, f32 inExposure, f32 inInvGamma, i32 inToneMapper)
{
	inC *= inExposure;
	inC = ToneMap(inC, inToneMapper);
	inC = cr::Pow(inC, cr::Float3(inInvGamma));
	auto byte = [](f32 inV) { return u32(cr::Clamp(inV, 0.0f, 1.0f) * 255.0f + 0.5f); };
	return byte(inC.r) | (byte(inC.g) << 8) | (byte(inC.b) << 16) | 0xff000000u; // RGBA8 in memory
}

// Point light falloff, identical to forward.frag.
CR_HD inline f32 PtPointAttenuation(f32 inDist, f32 inRange)
{
	f32 window = cr::Clamp(1.0f - cr::Pow(inDist / inRange, 4.0f), 0.0f, 1.0f);
	return window * window / (inDist * inDist + 1.0f);
}

// Bilinear filtering with repeat wrapping. inSrgb: colour converted from sRGB (colour maps), not for data maps
// (normal, metallic-roughness). Alpha is always linear.
CR_HD inline cr::Float4 PtSampleTexture(const PtSceneView& inScene, const PtTexture& inImage, cr::Float2 inUv, bool inSrgb = true)
{
	f32 x = inUv.x * inImage.Width - 0.5f, y = inUv.y * inImage.Height - 0.5f;
	f32 fx = cr::Floor(x), fy = cr::Floor(y);
	f32 tx = x - fx, ty = y - fy;
	auto texel = [&](i32 inIx, i32 inIy)
	{
		inIx = ((inIx % inImage.Width) + inImage.Width) % inImage.Width;
		inIy = ((inIy % inImage.Height) + inImage.Height) % inImage.Height;
		const u8* p = &inImage.Rgba[(usize(inIy) * inImage.Width + inIx) * 4];
		if (!inSrgb)
		{
			return cr::Float4(p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f, p[3] / 255.0f);
		}
		return cr::Float4(inScene.SrgbToLinear[p[0]], inScene.SrgbToLinear[p[1]], inScene.SrgbToLinear[p[2]], p[3] / 255.0f);
	};
	i32 ix = i32(fx), iy = i32(fy);
	return cr::Mix(cr::Mix(texel(ix, iy), texel(ix + 1, iy), tx), cr::Mix(texel(ix, iy + 1), texel(ix + 1, iy + 1), tx), ty);
}

// The normal of a normal map around the vertex normal inN, in the frame forward.frag builds.
CR_HD inline cr::Float3 PtMapNormal(
	const PtSceneView& inScene, const PtTexture& inMap, cr::Float2 inUv, const cr::Float3& inN, const cr::Float4& inTangent)
{
	cr::Float3 t = cr::Float3(inTangent) - inN * cr::Dot(inN, cr::Float3(inTangent));
	if (cr::Dot(t, t) <= 1e-12f)
	{
		return inN;
	}
	t = cr::Normalize(t);
	const cr::Float3 b = cr::Cross(inN, t) * inTangent.w;
	const cr::Float3 tn = cr::Float3(PtSampleTexture(inScene, inMap, inUv, false)) * 2.0f - 1.0f;
	return cr::Normalize(t * tn.x + b * tn.y + inN * tn.z);
}

// Chance of sampling the GGX lobe instead of the cosine one: the specular share of what the surface reflects.
CR_HD inline f32 PtSpecularProbability(const Brdf& inBrdf)
{
	const f32 specular = PtLuminance(inBrdf.SpecularAlbedo);
	const f32 diffuse = PtLuminance(inBrdf.DiffuseColor);
	if (specular <= 0.0f || diffuse <= 0.0f)
	{
		return specular > 0.0f ? 1.0f : 0.0f;
	}
	return cr::Clamp(specular / (specular + diffuse), 0.1f, 0.9f); // neither lobe is left to chance
}

// Pdf of the lobe mixture used for sampling (one-sample estimator over both lobes: unbiased).
CR_HD inline f32 PtPdf(const Brdf& inBrdf, f32 inSpecularProbability, const cr::Float3& inN, const cr::Float3& inWo, const cr::Float3& inWi)
{
	f32 pdf = (1.0f - inSpecularProbability) * CosineHemispherePdf(cr::Max(cr::Dot(inN, inWi), 0.0f));
	if (inSpecularProbability > 0.0f)
	{
		const f32 noH = cr::Min(cr::Dot(inN, cr::Normalize(inWo + inWi)), 1.0f);
		pdf += inSpecularProbability * GgxReflectionPdf(cr::Min(cr::Dot(inN, inWo), 1.0f), noH, inBrdf.Alpha);
	}
	return pdf;
}

// Surface alpha: material opacity x base colour texture alpha.
CR_HD inline f32 PtAlpha(const PtSceneView& inScene, const PtMaterial& inMat, cr::Float2 inUv)
{
	return inMat.BaseColorTexture >= 0 ? inMat.Opacity * PtSampleTexture(inScene, inScene.Textures[inMat.BaseColorTexture], inUv).a : inMat.Opacity;
}

// Fraction of light reaching the end of a shadow ray when the scene has see-through surfaces: blended
// ones let (1 - alpha) through, cut-out ones everything where alpha is below 0.5. The rest block, glass
// included (it is a delta lobe: its light arrives as caustics, found by BSDF sampling). A ray crossing
// more than 16 surfaces counts as blocked.
CR_HD inline f32 PtShadowVisibility(const PtSceneView& inScene, Ray inRay)
{
	f32 visibility = 1.0f;
	for (i32 i = 0; i < 16 && visibility > 0.0f; ++i)
	{
		Hit hit;
		if (!TraverseBvh<false>(inScene.Bvh, inRay, hit))
		{
			return visibility;
		}
		const PtTriangle& tri = inScene.Triangles[hit.Triangle];
		const PtMaterial& mat = inScene.Materials[tri.Material];
		f32 w = 1.0f - hit.U - hit.V;
		const f32 alpha = PtAlpha(inScene, mat, tri.Uv0 * w + tri.Uv1 * hit.U + tri.Uv2 * hit.V);
		if (mat.Blend ? mat.Transmission > 0.0f : alpha >= 0.5f)
		{
			return 0.0f;
		}
		if (mat.Blend)
		{
			visibility *= 1.0f - cr::Clamp(alpha, 0.0f, 1.0f);
		}
		inRay.Origin += inRay.Direction * (hit.T + inScene.Epsilon);
		inRay.TMax -= hit.T + inScene.Epsilon;
		if (inRay.TMax <= 0.0f)
		{
			return visibility;
		}
	}
	return 0.0f;
}

// MIS weight of the strategy with density a against the one with density b (power heuristic).
CR_HD inline f32 PtMisWeight(f32 inA, f32 inB)
{
	const f32 r = inB / inA;
	return 1.0f / (1.0f + r * r);
}

// Smooth dielectric: picks reflection (probability = Fresnel) or refraction. `n` faces the incoming
// side (wo). Returns false if the new direction is not usable.
CR_HD inline bool PtSampleDielectric(const PtMaterial& inMat,
                                     bool inEntering,
                                     const cr::Float3& inN,
                                     const cr::Float3& inNg,
                                     const cr::Float3& inWo,
                                     f32 inU,
                                     cr::Float3& outWi,
                                     bool& outRefracted)
{
	const f32 eta = inEntering ? 1.0f / inMat.Ior : inMat.Ior; // n1 / n2
	const f32 cosI = cr::Min(cr::Dot(inN, inWo), 1.0f);
	const f32 sin2T = eta * eta * (1.0f - cosI * cosI);
	f32 fresnel = 1.0f; // total internal reflection
	f32 cosT = 0.0f;
	if (sin2T < 1.0f)
	{
		cosT = cr::Sqrt(1.0f - sin2T);
		const f32 rs = (eta * cosI - cosT) / (eta * cosI + cosT);
		const f32 rp = (cosI - eta * cosT) / (cosI + eta * cosT);
		fresnel = 0.5f * (rs * rs + rp * rp);
	}
	outRefracted = inU >= fresnel;
	outWi = outRefracted ? cr::Normalize(-inWo * eta + inN * (eta * cosI - cosT)) : cr::Reflect(-inWo, inN);
	const f32 side = cr::Dot(inNg, outWi);
	return outRefracted ? side < 0.0f : side > 0.0f;
}

// Rough dielectric (Walter et al., "Microfacet Models for Refraction through Rough Surfaces", 2007): the
// smooth case above, applied to a visible GGX normal instead of the surface normal. Sampling those
// normals and choosing reflection by the Fresnel term leaves the weight G2 / G1(wo); with a separable
// Smith G2 that is the masking of the new direction. Single scattering: energy is lost at high
// roughness. `outWeight` multiplies the throughput.
CR_HD inline bool PtSampleRoughDielectric(const PtMaterial& inMat,
                                          bool inEntering,
                                          const cr::Float3& inN,
                                          const cr::Float3& inNg,
                                          const cr::Float3& inWo,
                                          f32 inAlpha,
                                          f32 inU,
                                          const cr::Float2& inU2,
                                          cr::Float3& outWi,
                                          bool& outRefracted,
                                          f32& outWeight)
{
	cr::Float3 t, b;
	BuildOrthonormalBasis(inN, t, b);
	const cr::Float3 v(cr::Dot(inWo, t), cr::Dot(inWo, b), cr::Dot(inWo, inN));
	const cr::Float3 h = SampleGgxVisibleNormal(v, inAlpha, inU2);
	const cr::Float3 m = cr::Normalize(t * h.x + b * h.y + inN * h.z);
	if (cr::Dot(m, inWo) <= 0.0f || !PtSampleDielectric(inMat, inEntering, m, inNg, inWo, inU, outWi, outRefracted))
	{
		return false;
	}
	outWeight = SmithGgxG1(cr::Abs(cr::Dot(inN, outWi)), inAlpha);
	return outWeight > 0.0f;
}

// Radiance along one camera ray.
CR_HD inline cr::Float3 PtTracePath(const PtSceneView& inScene, Ray inRay, Pcg32& inoutRng)
{
	cr::Float3 radiance(0.0f);
	cr::Float3 throughput(1.0f);
	// BSDF pdf of the current ray, for the MIS weight of an escape. 0: the environment was not sampled
	// for it (camera ray, glass), so the escape counts fully.
	f32 bsdfPdf = 0.0f;

	for (i32 bounce = 0; bounce < kPT_MAX_BOUNCES; ++bounce)
	{
		Hit hit;
		if (!TraverseBvh<false>(inScene.Bvh, inRay, hit))
		{
			cr::Float3 sky = PtSky(inScene, inRay.Direction);
			if (inScene.EnvironmentCdf && bsdfPdf > 0.0f)
			{
				sky *= PtMisWeight(bsdfPdf, EnvironmentPdf(inScene.EnvironmentCdf, inScene.EnvironmentRes, inRay.Direction));
			}
			radiance += throughput * sky;
			break;
		}

		const PtTriangle& tri = inScene.Triangles[hit.Triangle];
		const PtMaterial& mat = inScene.Materials[tri.Material];
		cr::Float3 position = inRay.Origin + inRay.Direction * hit.T;
		f32 w = 1.0f - hit.U - hit.V;
		cr::Float2 uv = tri.Uv0 * w + tri.Uv1 * hit.U + tri.Uv2 * hit.V;
		cr::Float3 baseColor = mat.BaseColor;
		f32 alpha = mat.Opacity;
		if (mat.BaseColorTexture >= 0)
		{
			cr::Float4 texel = PtSampleTexture(inScene, inScene.Textures[mat.BaseColorTexture], uv);
			baseColor *= cr::Float3(texel);
			alpha *= texel.a;
		}

		// Cut-out transparency: continue the ray unchanged. Blended surfaces let (1 - alpha) of the
		// paths through, which averages to the same see-through as the raster kernels' alpha blending.
		if (mat.Blend ? inoutRng.NextFloat() >= alpha : alpha < 0.5f)
		{
			inRay.Origin = position + inRay.Direction * inScene.Epsilon;
			continue;
		}

		// Emission is only found by hitting it (no area light sampling), so it is counted on every hit.
		cr::Float3 emissive = mat.Emissive;
		if (mat.EmissiveTexture >= 0)
		{
			emissive *= cr::Float3(PtSampleTexture(inScene, inScene.Textures[mat.EmissiveTexture], uv));
		}
		radiance += throughput * emissive;

		// Orient both normals towards the side the ray came from.
		cr::Float3 wo = -inRay.Direction;
		cr::Float3 ng = tri.GeometricNormal;
		cr::Float3 n = cr::Normalize(tri.N0 * w + tri.N1 * hit.U + tri.N2 * hit.V);
		if (cr::Dot(ng, wo) < 0.0f)
		{
			ng = -ng;
		}
		const bool backFace = cr::Dot(n, ng) < 0.0f;
		cr::Float3 mapped = n;
		if (mat.NormalTexture >= 0)
		{
			const cr::Float4 tangent = tri.T0 * w + tri.T1 * hit.U + tri.T2 * hit.V;
			mapped = PtMapNormal(inScene, inScene.Textures[mat.NormalTexture], uv, n, tangent);
		}
		if (backFace)
		{
			n = -n;
			mapped = -mapped;
		}
		if (mat.NormalTexture >= 0 && cr::Dot(mapped, wo) > 0.0f) // else keep the vertex normal: it faces the viewer
		{
			n = mapped;
		}
		cr::Float3 origin = position + ng * inScene.Epsilon;

		f32 metallic = mat.Metallic;
		f32 roughness = mat.Roughness;
		if (mat.MetallicRoughnessTexture >= 0)
		{
			const cr::Float4 texel = PtSampleTexture(inScene, inScene.Textures[mat.MetallicRoughnessTexture], uv, false);
			roughness *= texel.g;
			metallic *= texel.b;
		}

		// Glass, taken with probability `transmission` (no light sampling for it): a delta lobe when smooth,
		// a rough dielectric otherwise.
		if (mat.Transmission > 0.0f && (mat.Transmission >= 1.0f || inoutRng.NextFloat() < mat.Transmission))
		{
			const bool entering = cr::Dot(tri.GeometricNormal, inRay.Direction) < 0.0f;
			cr::Float3 wi;
			bool refracted = false;
			const f32 choice = inoutRng.NextFloat();
			if (roughness > kMIN_ROUGHNESS)
			{
				const cr::Float2 microfacet = inoutRng.NextFloat2();
				f32 weight = 0.0f;
				if (!PtSampleRoughDielectric(mat, entering, n, ng, wo, RoughnessToAlpha(roughness), choice, microfacet, wi, refracted, weight))
				{
					break;
				}
				throughput *= weight;
			}
			else if (!PtSampleDielectric(mat, entering, n, ng, wo, choice, wi, refracted))
			{
				break;
			}
			if (refracted)
			{
				throughput *= mat.BaseColor;
				origin = position - ng * inScene.Epsilon;
			}
			if (PtMaxComponent(throughput) <= 0.0f)
			{
				break;
			}
			if (bounce >= kPT_ROULETTE_START)
			{
				f32 survive = cr::Min(PtMaxComponent(throughput), 0.95f);
				if (inoutRng.NextFloat() >= survive)
				{
					break;
				}
				throughput /= survive;
			}
			inRay = {origin, wi, 0.0f, cr::Infinity<f32>()};
			bsdfPdf = 0.0f;
			continue;
		}

		// Smooth shading can turn the normal away from the viewer at silhouettes, where the BRDF would
		// be black: use the geometric normal there.
		if (cr::Dot(n, wo) <= 0.0f)
		{
			n = ng;
		}
		const Brdf brdf = MakeBrdf(baseColor, metallic, roughness, mat.Reflectance, inScene.Dfg, cr::Clamp(cr::Dot(n, wo), 0.0f, 1.0f));
		const f32 specularProbability = PtSpecularProbability(brdf);

		// Next-event estimation for delta lights (they can never be hit by a sampled ray).
		for (u32 l = 0; l < inScene.LightCount; ++l)
		{
			const Light& light = inScene.Lights[l];
			cr::Float3 wi;
			cr::Float3 li = light.Color * light.Intensity;
			Ray shadow{origin, {}, 0.0f, cr::Infinity<f32>()};
			if (light.Type == LightType::eDIRECTIONAL)
			{
				wi = -cr::Normalize(light.Direction);
			}
			else
			{
				cr::Float3 toLight = light.Position - origin;
				f32 dist = cr::Length(toLight);
				wi = toLight / dist;
				li *= PtPointAttenuation(dist, light.Range);
				shadow.TMax = dist;
			}
			f32 cosTheta = cr::Dot(n, wi);
			if (cosTheta <= 0.0f || cr::Dot(ng, wi) <= 0.0f || PtMaxComponent(li) <= 0.0f)
			{
				continue;
			}
			shadow.Direction = wi;
			if (light.CastShadows)
			{
				if (inScene.HasTranslucent)
				{
					li *= PtShadowVisibility(inScene, shadow);
					if (PtMaxComponent(li) <= 0.0f)
					{
						continue;
					}
				}
				else
				{
					Hit unused;
					if (TraverseBvh<true>(inScene.Bvh, shadow, unused))
					{
						continue;
					}
				}
			}
			radiance += throughput * BrdfEval(brdf, n, wo, wi) * li * cosTheta;
		}

		// Next-event estimation for the environment.
		if (inScene.EnvironmentCdf)
		{
			const f32 u0 = inoutRng.NextFloat();
			const cr::Float2 u = inoutRng.NextFloat2();
			f32 lightPdf = 0.0f;
			const cr::Float3 wi = SampleEnvironment(inScene.EnvironmentCdf, inScene.EnvironmentRes, u0, u.x, u.y, lightPdf);
			const f32 cosTheta = cr::Dot(n, wi);
			if (lightPdf > 0.0f && cosTheta > 0.0f && cr::Dot(ng, wi) > 0.0f)
			{
				// shortcut: shadow rays are blocked by cut-out (opacity < 0.5) and blended glass
				// surfaces that path rays can pass, so sky light behind them comes out too dark; give
				// this ray its own visibility rule if a scene needs it.
				const Ray shadow{origin, wi, 0.0f, cr::Infinity<f32>()};
				f32 visibility = 0.0f;
				if (inScene.HasTranslucent)
				{
					visibility = PtShadowVisibility(inScene, shadow);
				}
				else
				{
					Hit unused;
					visibility = TraverseBvh<true>(inScene.Bvh, shadow, unused) ? 0.0f : 1.0f;
				}
				if (visibility > 0.0f)
				{
					const f32 weight = PtMisWeight(lightPdf, PtPdf(brdf, specularProbability, n, wo, wi));
					radiance += throughput * BrdfEval(brdf, n, wo, wi) * PtSky(inScene, wi) * (visibility * cosTheta * weight / lightPdf);
				}
			}
		}

		// Sample the next direction from the lobe mixture.
		const bool specularLobe = inoutRng.NextFloat() < specularProbability;
		const cr::Float2 u = inoutRng.NextFloat2();
		cr::Float3 t, b;
		BuildOrthonormalBasis(n, t, b);
		cr::Float3 local;
		if (specularLobe)
		{
			const cr::Float3 v(cr::Dot(wo, t), cr::Dot(wo, b), cr::Dot(wo, n));
			const cr::Float3 h = SampleGgxVisibleNormal(v, brdf.Alpha, u);
			local = h * (2.0f * cr::Dot(v, h)) - v;
		}
		else
		{
			local = SampleCosineHemisphere(u);
		}
		cr::Float3 wi = cr::Normalize(t * local.x + b * local.y + n * local.z);
		f32 cosTheta = cr::Dot(n, wi);
		if (cosTheta <= 0.0f || cr::Dot(ng, wi) <= 0.0f)
		{
			break; // below the surface: zero contribution
		}
		f32 pdf = PtPdf(brdf, specularProbability, n, wo, wi);
		if (pdf <= 0.0f)
		{
			break;
		}
		throughput *= BrdfEval(brdf, n, wo, wi) * cosTheta / pdf;
		if (PtMaxComponent(throughput) <= 0.0f)
		{
			break; // black surface
		}

		// Russian roulette: kill low-throughput paths, boost survivors to stay unbiased.
		if (bounce >= kPT_ROULETTE_START)
		{
			f32 survive = cr::Min(PtMaxComponent(throughput), 0.95f);
			if (inoutRng.NextFloat() >= survive)
			{
				break;
			}
			throughput /= survive;
		}
		bsdfPdf = pdf;
		inRay = {origin, wi, 0.0f, cr::Infinity<f32>()};
	}
	return radiance;
}

// A debug view (cr/DebugView.h): the data of the first visible surface along one camera ray, raw. Cut-out surfaces and fully
// transparent blended ones are looked through (as forward.frag discards them); a miss is black. No random numbers, no bounces.
CR_HD inline cr::Float3 PtDebugColor(const PtSceneView& inScene, Ray inRay, i32 inMode)
{
	for (i32 step = 0; step < kPT_MAX_BOUNCES; ++step)
	{
		Hit hit;
		if (!TraverseBvh<false>(inScene.Bvh, inRay, hit))
		{
			break;
		}
		const PtTriangle& tri = inScene.Triangles[hit.Triangle];
		const PtMaterial& mat = inScene.Materials[tri.Material];
		const cr::Float3 position = inRay.Origin + inRay.Direction * hit.T;
		const f32 w = 1.0f - hit.U - hit.V;
		const cr::Float2 uv = tri.Uv0 * w + tri.Uv1 * hit.U + tri.Uv2 * hit.V;
		cr::Float3 baseColor = mat.BaseColor;
		f32 alpha = mat.Opacity;
		if (mat.BaseColorTexture >= 0)
		{
			const cr::Float4 texel = PtSampleTexture(inScene, inScene.Textures[mat.BaseColorTexture], uv);
			baseColor *= cr::Float3(texel);
			alpha *= texel.a;
		}
		if (mat.Blend ? alpha <= 0.0f : alpha < 0.5f)
		{
			inRay.Origin = position + inRay.Direction * inScene.Epsilon;
			continue;
		}

		switch (DebugView(inMode))
		{
		case DebugView::eBASE_COLOR:
			return baseColor;
		case DebugView::eNORMAL:
		{
			// The shading normal as the integrator derives it.
			const cr::Float3 wo = -inRay.Direction;
			cr::Float3 ng = tri.GeometricNormal;
			cr::Float3 n = cr::Normalize(tri.N0 * w + tri.N1 * hit.U + tri.N2 * hit.V);
			if (cr::Dot(ng, wo) < 0.0f)
			{
				ng = -ng;
			}
			const bool backFace = cr::Dot(n, ng) < 0.0f;
			cr::Float3 mapped = n;
			if (mat.NormalTexture >= 0)
			{
				mapped = PtMapNormal(inScene, inScene.Textures[mat.NormalTexture], uv, n, tri.T0 * w + tri.T1 * hit.U + tri.T2 * hit.V);
			}
			if (backFace)
			{
				n = -n;
				mapped = -mapped;
			}
			if (mat.NormalTexture >= 0 && cr::Dot(mapped, wo) > 0.0f)
			{
				n = mapped;
			}
			if (cr::Dot(n, wo) <= 0.0f)
			{
				n = ng;
			}
			return n * 0.5f + 0.5f;
		}
		case DebugView::eROUGHNESS:
		case DebugView::eMETALLIC:
		{
			f32 roughness = mat.Roughness;
			f32 metallic = mat.Metallic;
			if (mat.MetallicRoughnessTexture >= 0)
			{
				const cr::Float4 texel = PtSampleTexture(inScene, inScene.Textures[mat.MetallicRoughnessTexture], uv, false);
				roughness *= texel.g;
				metallic *= texel.b;
			}
			const f32 value = DebugView(inMode) == DebugView::eROUGHNESS ? cr::Clamp(roughness, f32(kMIN_ROUGHNESS), 1.0f) : metallic;
			return cr::Float3(value);
		}
		case DebugView::eAMBIENT_OCCLUSION:
		{
			f32 occlusion = mat.AmbientOcclusion;
			if (mat.OcclusionTexture >= 0)
			{
				occlusion *= PtSampleTexture(inScene, inScene.Textures[mat.OcclusionTexture], uv, false).r;
			}
			return cr::Float3(occlusion);
		}
		case DebugView::eEMISSIVE:
		{
			cr::Float3 emissive = mat.Emissive;
			if (mat.EmissiveTexture >= 0)
			{
				emissive *= cr::Float3(PtSampleTexture(inScene, inScene.Textures[mat.EmissiveTexture], uv));
			}
			return emissive;
		}
		default:
			return cr::Float3(alpha);
		}
	}
	return cr::Float3(0.0f);
}

// A debug value as RGBA8: no exposure, tone map or gamma.
CR_HD inline u32 PtRawToPixel(cr::Float3 inC)
{
	auto byte = [](f32 inV) { return u32(cr::Clamp(inV, 0.0f, 1.0f) * 255.0f + 0.5f); };
	return byte(inC.r) | (byte(inC.g) << 8) | (byte(inC.b) << 16) | 0xff000000u;
}

// Adds sample number `sampleIndex` of pixel (x, y) to `accum` and returns the tone-mapped average.
CR_HD inline u32 PtShadePixel(const PtSceneView& inScene, const PtView& inView, i32 inX, i32 inY, u32 inSampleIndex, cr::Float3& inoutAccum)
{
	if (inView.DebugMode != 0)
	{
		// The pixel centre, always the same value: nothing to accumulate (the buffer holds the value of the last call).
		const cr::Float2 ndc((inX + 0.5f) / inView.Width * 2.0f - 1.0f, 1.0f - (inY + 0.5f) / inView.Height * 2.0f);
		const Ray ray{inView.Position, cr::Normalize(inView.Forward + ndc.x * inView.Right + ndc.y * inView.Up)};
		inoutAccum = PtDebugColor(inScene, ray, inView.DebugMode);
		return PtRawToPixel(inoutAccum);
	}
	const auto pixel = u32(inY * inView.Width + inX);
	Pcg32 rng(pixel, inSampleIndex); // one stream per (pixel, sample): deterministic
	cr::Float2 jitter = rng.NextFloat2();
	cr::Float2 ndc((inX + jitter.x) / inView.Width * 2.0f - 1.0f, 1.0f - (inY + jitter.y) / inView.Height * 2.0f);
	Ray ray{inView.Position, cr::Normalize(inView.Forward + ndc.x * inView.Right + ndc.y * inView.Up)};

	cr::Float3 l = PtTracePath(inScene, ray, rng);
	// shortcut: NaN/inf samples (numerical failures) are dropped; log them if they ever show up.
	// x - x == 0 only for finite x (isfinite is host-only in CUDA device code with MSVC).
	if (l.x - l.x == 0.0f && l.y - l.y == 0.0f && l.z - l.z == 0.0f)
	{
		inoutAccum += l;
	}
	return PtToPixel(inoutAccum * (1.0f / f32(inSampleIndex + 1)), inScene.Exposure, inScene.InvGamma, inScene.ToneMapper);
}

} // namespace cr
