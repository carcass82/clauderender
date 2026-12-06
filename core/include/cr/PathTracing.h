#pragma once

// The path tracing integrator, shared by the CPU (`pt`) and CUDA (`cuda`) kernels: both call
// ShadePixel() with the same data, so they run the same algorithm with the same random streams.
// Everything here is header-only and CR_HD (host + device). Scene preparation is in cr/PtScene.h.
//
// - one sample per pixel per call, accumulated by the caller;
// - emissive surfaces are found by BSDF sampling, delta lights (sun/point) by next-event estimation;
// - an environment cube map is also importance sampled, combined with BSDF sampling by multiple
//   importance sampling (power heuristic);
// - Blinn-Phong materials as Lambert + normalized Phong lobes, one-sample lobe mixture;
// - Russian roulette after a few bounces.

#include "cr/BvhTraversal.h"
#include "cr/CubeMap.h"
#include "cr/EnvironmentSampling.h"
#include "cr/HostDevice.h"
#include "cr/Random.h"
#include "cr/Scene.h"
#include "cr/Types.h"

#include <glm/common.hpp>
#include <glm/exponential.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cr
{

inline constexpr int kPT_MAX_BOUNCES = 64;
inline constexpr int kPT_ROULETTE_START = 3;

// Per-triangle shading data, indexed like the BVH input.
struct PtTriangle
{
	glm::vec3 N0, N1, N2; // world-space vertex normals
	glm::vec2 Uv0, Uv1, Uv2;
	glm::vec3 GeometricNormal;
	int Material = 0;
};

// Material converted for path tracing (linear, energy conserving).
struct PtMaterial
{
	glm::vec3 Diffuse{0.0f};
	glm::vec3 Specular{0.0f};
	glm::vec3 Emissive{0.0f};
	float Shininess = 1.0f;
	float DiffuseProbability = 1.0f; // chance of sampling the diffuse lobe
	int DiffuseTexture = -1;
	float Opacity = 1.0f;
	bool Blend = false;        // partly see-through (opacity x texture alpha), else cut-out below 0.5
	float Transmission = 0.0f; // chance of the glass (smooth dielectric) event
	float Ior = 1.5f;
	glm::vec3 Tint{1.0f}; // glass colour: the unscaled diffuse
};

// RGBA8 sRGB texels, rows as in cr::Image.
struct PtTexture
{
	int Width = 0, Height = 0;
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
	const PtTexture* Textures = nullptr;    // indexed like Scene::images
	const float* SrgbToLinear = nullptr;    // 256 entries
	glm::vec3 Background{0.0f};             // environment radiance
	float Epsilon = 1e-4f;                  // ray offset, scaled to the scene size
	bool HasTranslucent = false;            // shadow rays must look through blended surfaces
	const glm::vec3* Environment = nullptr; // cube map replacing `background` (cr/CubeMap.h)
	int EnvironmentSize = 0;
	float Exposure = 1.0f;
	const float* EnvironmentCdf = nullptr; // importance sampling (cr/EnvironmentSampling.h)
	int EnvironmentRes = 0;
};

// Camera rays and image size for one accumulation run.
struct PtView
{
	glm::vec3 Position{0.0f}, Forward{0.0f}, Right{0.0f}, Up{0.0f};
	int Width = 0, Height = 0;
	bool operator==(const PtView&) const = default;
};

CR_HD inline float PtLuminance(const glm::vec3& inC)
{
	return glm::dot(inC, glm::vec3(0.2126f, 0.7152f, 0.0722f));
}

CR_HD inline float PtMaxComponent(const glm::vec3& inC)
{
	return std::max(inC.x, std::max(inC.y, inC.z));
}

CR_HD inline glm::vec3 PtSky(const PtSceneView& inScene, const glm::vec3& inDirection)
{
	if (!inScene.Environment)
	{
		return inScene.Background;
	}
	const int size = inScene.EnvironmentSize;
	return SampleCubeBilinear<glm::vec3>(CubeFromWorld(inDirection),
	                                     size,
	                                     [&](int inFace, int inX, int inY)
	                                     { return inScene.Environment[(usize(inFace) * size + inY) * size + inX]; });
}

// Same tone map + gamma as shaders/glsl/forward.frag, so kernels can be compared.
CR_HD inline u32 PtToPixel(glm::vec3 inC, float inExposure)
{
	inC *= inExposure;
	inC = inC / (1.0f + inC);
	inC = glm::pow(inC, glm::vec3(1.0f / 2.2f));
	auto byte = [](float inV) { return u32(std::clamp(inV, 0.0f, 1.0f) * 255.0f + 0.5f); };
	return byte(inC.r) | (byte(inC.g) << 8) | (byte(inC.b) << 16) | 0xff000000u; // RGBA8 in memory
}

// Point light falloff, identical to forward.frag.
CR_HD inline float PtPointAttenuation(float inDist, float inRange)
{
	float window = std::clamp(1.0f - std::pow(inDist / inRange, 4.0f), 0.0f, 1.0f);
	return window * window / (inDist * inDist + 1.0f);
}

// Bilinear filtering with repeat wrapping, colour converted from sRGB, alpha linear.
CR_HD inline glm::vec4 PtSampleTexture(const PtSceneView& inScene, const PtTexture& inImage, glm::vec2 inUv)
{
	float x = inUv.x * inImage.Width - 0.5f, y = inUv.y * inImage.Height - 0.5f;
	float fx = std::floor(x), fy = std::floor(y);
	float tx = x - fx, ty = y - fy;
	auto texel = [&](int inIx, int inIy)
	{
		inIx = ((inIx % inImage.Width) + inImage.Width) % inImage.Width;
		inIy = ((inIy % inImage.Height) + inImage.Height) % inImage.Height;
		const u8* p = &inImage.Rgba[(usize(inIy) * inImage.Width + inIx) * 4];
		return glm::vec4(inScene.SrgbToLinear[p[0]],
		                 inScene.SrgbToLinear[p[1]],
		                 inScene.SrgbToLinear[p[2]],
		                 p[3] / 255.0f);
	};
	int ix = int(fx), iy = int(fy);
	return glm::mix(glm::mix(texel(ix, iy), texel(ix + 1, iy), tx),
	                glm::mix(texel(ix, iy + 1), texel(ix + 1, iy + 1), tx),
	                ty);
}

// BRDF value: Lambert + normalized modified Phong, f = kd/pi + ks (n+2)/(2pi) cos^n(R, wi).
CR_HD inline glm::vec3 PtEval(const PtMaterial& inM,
                              const glm::vec3& inAlbedo,
                              const glm::vec3& inN,
                              const glm::vec3& inWo,
                              const glm::vec3& inWi)
{
	glm::vec3 f = inAlbedo * glm::one_over_pi<float>();
	if (inM.DiffuseProbability < 1.0f)
	{
		glm::vec3 r = glm::reflect(-inWo, inN);
		float cosR = glm::dot(r, inWi);
		if (cosR > 0.0f)
		{
			f += inM.Specular * (inM.Shininess + 2.0f) * glm::one_over_two_pi<float>() * std::pow(cosR, inM.Shininess);
		}
	}
	return f;
}

// Pdf of the lobe mixture used for sampling (one-sample estimator over both lobes: unbiased).
CR_HD inline float PtPdf(const PtMaterial& inM, const glm::vec3& inN, const glm::vec3& inWo, const glm::vec3& inWi)
{
	float pdf = inM.DiffuseProbability * CosineHemispherePdf(std::max(glm::dot(inN, inWi), 0.0f));
	if (inM.DiffuseProbability < 1.0f)
	{
		pdf += (1.0f - inM.DiffuseProbability) * PhongLobePdf(glm::dot(glm::reflect(-inWo, inN), inWi), inM.Shininess);
	}
	return pdf;
}

// Surface alpha: material opacity x diffuse texture alpha.
CR_HD inline float PtAlpha(const PtSceneView& inScene, const PtMaterial& inMat, glm::vec2 inUv)
{
	return inMat.DiffuseTexture >= 0
			   ? inMat.Opacity * PtSampleTexture(inScene, inScene.Textures[inMat.DiffuseTexture], inUv).a
			   : inMat.Opacity;
}

// Fraction of light reaching the end of a shadow ray when the scene has blended surfaces: they let
// (1 - alpha) through. Opaque, cut-out and glass surfaces block (glass is a delta lobe: its light
// arrives as caustics, found by BSDF sampling).
CR_HD inline float PtShadowVisibility(const PtSceneView& inScene, Ray inRay)
{
	float visibility = 1.0f;
	for (int i = 0; i < 16 && visibility > 0.0f; ++i)
	{
		Hit hit;
		if (!TraverseBvh<false>(inScene.Bvh, inRay, hit))
		{
			return visibility;
		}
		const PtTriangle& tri = inScene.Triangles[hit.Triangle];
		const PtMaterial& mat = inScene.Materials[tri.Material];
		if (!mat.Blend || mat.Transmission > 0.0f)
		{
			return 0.0f;
		}
		float w = 1.0f - hit.U - hit.V;
		visibility *= 1.0f
		              - std::clamp(PtAlpha(inScene, mat, tri.Uv0 * w + tri.Uv1 * hit.U + tri.Uv2 * hit.V), 0.0f, 1.0f);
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
CR_HD inline float PtMisWeight(float inA, float inB)
{
	const float r = inB / inA;
	return 1.0f / (1.0f + r * r);
}

// Smooth dielectric: picks reflection (probability = Fresnel) or refraction. `n` faces the incoming
// side (wo). Returns false if the new direction is not usable.
CR_HD inline bool PtSampleDielectric(const PtMaterial& inMat,
                                     bool inEntering,
                                     const glm::vec3& inN,
                                     const glm::vec3& inNg,
                                     const glm::vec3& inWo,
                                     float inU,
                                     glm::vec3& outWi,
                                     bool& outRefracted)
{
	const float eta = inEntering ? 1.0f / inMat.Ior : inMat.Ior; // n1 / n2
	const float cosI = std::min(glm::dot(inN, inWo), 1.0f);
	const float sin2T = eta * eta * (1.0f - cosI * cosI);
	float fresnel = 1.0f; // total internal reflection
	float cosT = 0.0f;
	if (sin2T < 1.0f)
	{
		cosT = std::sqrt(1.0f - sin2T);
		const float rs = (eta * cosI - cosT) / (eta * cosI + cosT);
		const float rp = (cosI - eta * cosT) / (cosI + eta * cosT);
		fresnel = 0.5f * (rs * rs + rp * rp);
	}
	outRefracted = inU >= fresnel;
	outWi = outRefracted ? glm::normalize(-inWo * eta + inN * (eta * cosI - cosT)) : glm::reflect(-inWo, inN);
	const float side = glm::dot(inNg, outWi);
	return outRefracted ? side < 0.0f : side > 0.0f;
}

// Radiance along one camera ray.
CR_HD inline glm::vec3 PtTracePath(const PtSceneView& inScene, Ray inRay, Pcg32& inoutRng)
{
	glm::vec3 radiance(0.0f);
	glm::vec3 throughput(1.0f);
	// BSDF pdf of the current ray, for the MIS weight of an escape. 0: the environment was not sampled
	// for it (camera ray, glass), so the escape counts fully.
	float bsdfPdf = 0.0f;

	for (int bounce = 0; bounce < kPT_MAX_BOUNCES; ++bounce)
	{
		Hit hit;
		if (!TraverseBvh<false>(inScene.Bvh, inRay, hit))
		{
			glm::vec3 sky = PtSky(inScene, inRay.Direction);
			if (inScene.EnvironmentCdf && bsdfPdf > 0.0f)
			{
				sky *= PtMisWeight(bsdfPdf,
				                   EnvironmentPdf(inScene.EnvironmentCdf, inScene.EnvironmentRes, inRay.Direction));
			}
			radiance += throughput * sky;
			break;
		}

		const PtTriangle& tri = inScene.Triangles[hit.Triangle];
		const PtMaterial& mat = inScene.Materials[tri.Material];
		glm::vec3 position = inRay.Origin + inRay.Direction * hit.T;
		float w = 1.0f - hit.U - hit.V;
		glm::vec2 uv = tri.Uv0 * w + tri.Uv1 * hit.U + tri.Uv2 * hit.V;
		glm::vec3 albedo = mat.Diffuse;
		float alpha = mat.Opacity;
		if (mat.DiffuseTexture >= 0)
		{
			glm::vec4 texel = PtSampleTexture(inScene, inScene.Textures[mat.DiffuseTexture], uv);
			albedo *= glm::vec3(texel);
			alpha *= texel.a;
		}

		// Cut-out transparency: continue the ray unchanged. Blended surfaces let (1 - alpha) of the
		// paths through, which averages to the same see-through as the raster kernels' alpha blending.
		if (mat.Blend ? inoutRng.NextFloat() >= alpha : mat.Opacity < 0.5f)
		{
			inRay.Origin = position + inRay.Direction * inScene.Epsilon;
			continue;
		}

		// Emission is only found by hitting it (no area light sampling), so it is counted on every hit.
		radiance += throughput * mat.Emissive;

		// Orient both normals towards the side the ray came from.
		glm::vec3 wo = -inRay.Direction;
		glm::vec3 ng = tri.GeometricNormal;
		glm::vec3 n = glm::normalize(tri.N0 * w + tri.N1 * hit.U + tri.N2 * hit.V);
		if (glm::dot(ng, wo) < 0.0f)
		{
			ng = -ng;
		}
		if (glm::dot(n, ng) < 0.0f)
		{
			n = -n;
		}
		glm::vec3 origin = position + ng * inScene.Epsilon;

		// Glass: a delta lobe taken with probability `transmission` (no light sampling for it).
		if (mat.Transmission > 0.0f && (mat.Transmission >= 1.0f || inoutRng.NextFloat() < mat.Transmission))
		{
			const bool entering = glm::dot(tri.GeometricNormal, inRay.Direction) < 0.0f;
			glm::vec3 wi;
			bool refracted = false;
			if (!PtSampleDielectric(mat, entering, n, ng, wo, inoutRng.NextFloat(), wi, refracted))
			{
				break;
			}
			if (refracted)
			{
				throughput *= mat.Tint;
				origin = position - ng * inScene.Epsilon;
			}
			if (PtMaxComponent(throughput) <= 0.0f)
			{
				break;
			}
			if (bounce >= kPT_ROULETTE_START)
			{
				float survive = std::min(PtMaxComponent(throughput), 0.95f);
				if (inoutRng.NextFloat() >= survive)
				{
					break;
				}
				throughput /= survive;
			}
			inRay = {origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
			bsdfPdf = 0.0f;
			continue;
		}

		// Next-event estimation for delta lights (they can never be hit by a sampled ray).
		for (u32 l = 0; l < inScene.LightCount; ++l)
		{
			const Light& light = inScene.Lights[l];
			glm::vec3 wi;
			glm::vec3 li = light.Color * light.Intensity;
			Ray shadow{origin, {}, 0.0f, std::numeric_limits<float>::infinity()};
			if (light.Type == LightType::eDIRECTIONAL)
			{
				wi = -glm::normalize(light.Direction);
			}
			else
			{
				glm::vec3 toLight = light.Position - origin;
				float dist = glm::length(toLight);
				wi = toLight / dist;
				li *= PtPointAttenuation(dist, light.Range);
				shadow.TMax = dist;
			}
			float cosTheta = glm::dot(n, wi);
			if (cosTheta <= 0.0f || glm::dot(ng, wi) <= 0.0f || PtMaxComponent(li) <= 0.0f)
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
			radiance += throughput * PtEval(mat, albedo, n, wo, wi) * li * cosTheta;
		}

		// Next-event estimation for the environment.
		if (inScene.EnvironmentCdf)
		{
			const float u0 = inoutRng.NextFloat();
			const glm::vec2 u = inoutRng.NextFloat2();
			float lightPdf = 0.0f;
			const glm::vec3 wi
			    = SampleEnvironment(inScene.EnvironmentCdf, inScene.EnvironmentRes, u0, u.x, u.y, lightPdf);
			const float cosTheta = glm::dot(n, wi);
			if (lightPdf > 0.0f && cosTheta > 0.0f && glm::dot(ng, wi) > 0.0f)
			{
				// shortcut: shadow rays are blocked by cut-out (opacity < 0.5) and blended glass
				// surfaces that path rays can pass, so sky light behind them comes out too dark; give
				// this ray its own visibility rule if a scene needs it.
				const Ray shadow{origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
				float visibility = 0.0f;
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
					const float weight = PtMisWeight(lightPdf, PtPdf(mat, n, wo, wi));
					radiance += throughput * PtEval(mat, albedo, n, wo, wi) * PtSky(inScene, wi)
					            * (visibility * cosTheta * weight / lightPdf);
				}
			}
		}

		// Sample the next direction from the lobe mixture.
		bool diffuseLobe = inoutRng.NextFloat() < mat.DiffuseProbability;
		glm::vec3 axis = diffuseLobe ? n : glm::reflect(-wo, n);
		glm::vec3 local = diffuseLobe ? SampleCosineHemisphere(inoutRng.NextFloat2())
		                              : SamplePhongLobe(inoutRng.NextFloat2(), mat.Shininess);
		glm::vec3 t, b;
		BuildOrthonormalBasis(axis, t, b);
		glm::vec3 wi = glm::normalize(t * local.x + b * local.y + axis * local.z);
		float cosTheta = glm::dot(n, wi);
		if (cosTheta <= 0.0f || glm::dot(ng, wi) <= 0.0f)
		{
			break; // below the surface: zero contribution
		}
		float pdf = PtPdf(mat, n, wo, wi);
		if (pdf <= 0.0f)
		{
			break;
		}
		throughput *= PtEval(mat, albedo, n, wo, wi) * cosTheta / pdf;
		if (PtMaxComponent(throughput) <= 0.0f)
		{
			break; // black surface
		}

		// Russian roulette: kill low-throughput paths, boost survivors to stay unbiased.
		if (bounce >= kPT_ROULETTE_START)
		{
			float survive = std::min(PtMaxComponent(throughput), 0.95f);
			if (inoutRng.NextFloat() >= survive)
			{
				break;
			}
			throughput /= survive;
		}
		bsdfPdf = pdf;
		inRay = {origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
	}
	return radiance;
}

// Adds sample number `sampleIndex` of pixel (x, y) to `accum` and returns the tone-mapped average.
CR_HD inline u32 PtShadePixel(
	const PtSceneView& inScene, const PtView& inView, int inX, int inY, u32 inSampleIndex, glm::vec3& inoutAccum)
{
	const auto pixel = u32(inY * inView.Width + inX);
	Pcg32 rng(pixel, inSampleIndex); // one stream per (pixel, sample): deterministic
	glm::vec2 jitter = rng.NextFloat2();
	glm::vec2 ndc((inX + jitter.x) / inView.Width * 2.0f - 1.0f, 1.0f - (inY + jitter.y) / inView.Height * 2.0f);
	Ray ray{inView.Position, glm::normalize(inView.Forward + ndc.x * inView.Right + ndc.y * inView.Up)};

	glm::vec3 l = PtTracePath(inScene, ray, rng);
	// shortcut: NaN/inf samples (numerical failures) are dropped; log them if they ever show up.
	// x - x == 0 only for finite x (std::isfinite is host-only in CUDA device code with MSVC).
	if (l.x - l.x == 0.0f && l.y - l.y == 0.0f && l.z - l.z == 0.0f)
	{
		inoutAccum += l;
	}
	return PtToPixel(inoutAccum * (1.0f / float(inSampleIndex + 1)), inScene.Exposure);
}

} // namespace cr
