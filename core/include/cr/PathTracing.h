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

inline constexpr int kPtMaxBounces = 64;
inline constexpr int kPtRouletteStart = 3;

// Per-triangle shading data, indexed like the BVH input.
struct PtTriangle
{
	glm::vec3 n0, n1, n2; // world-space vertex normals
	glm::vec2 uv0, uv1, uv2;
	glm::vec3 geometricNormal;
	int material = 0;
};

// Material converted for path tracing (linear, energy conserving).
struct PtMaterial
{
	glm::vec3 diffuse{0.0f};
	glm::vec3 specular{0.0f};
	glm::vec3 emissive{0.0f};
	float shininess = 1.0f;
	float diffuseProbability = 1.0f; // chance of sampling the diffuse lobe
	int diffuseTexture = -1;
	float opacity = 1.0f;
	bool blend = false; // partly see-through (opacity x texture alpha), else cut-out below 0.5
	float transmission = 0.0f; // chance of the glass (smooth dielectric) event
	float ior = 1.5f;
	glm::vec3 tint{1.0f}; // glass colour: the unscaled diffuse
};

// RGBA8 sRGB texels, rows as in cr::Image.
struct PtTexture
{
	int width = 0, height = 0;
	const uint8_t* rgba = nullptr;
};

// Everything the integrator reads, as plain pointers (host or device memory).
struct PtSceneView
{
	BvhView bvh;
	const PtTriangle* triangles = nullptr;
	const PtMaterial* materials = nullptr;
	const Light* lights = nullptr;
	uint32_t lightCount = 0;
	const PtTexture* textures = nullptr;    // indexed like Scene::images
	const float* srgbToLinear = nullptr;    // 256 entries
	glm::vec3 background{0.0f};             // environment radiance
	float epsilon = 1e-4f;                  // ray offset, scaled to the scene size
	bool hasTranslucent = false;            // shadow rays must look through blended surfaces
	const glm::vec3* environment = nullptr; // cube map replacing `background` (cr/CubeMap.h)
	int environmentSize = 0;
	float exposure = 1.0f;
	const float* environmentCdf = nullptr; // importance sampling (cr/EnvironmentSampling.h)
	int environmentRes = 0;
};

// Camera rays and image size for one accumulation run.
struct PtView
{
	glm::vec3 position{0.0f}, forward{0.0f}, right{0.0f}, up{0.0f};
	int width = 0, height = 0;
	bool operator==(const PtView&) const = default;
};

CR_HD inline float PtLuminance(const glm::vec3& c)
{
	return glm::dot(c, glm::vec3(0.2126f, 0.7152f, 0.0722f));
}

CR_HD inline float PtMaxComponent(const glm::vec3& c)
{
	return std::max(c.x, std::max(c.y, c.z));
}

CR_HD inline glm::vec3 PtSky(const PtSceneView& scene, const glm::vec3& direction)
{
	if (!scene.environment)
	{
		return scene.background;
	}
	const int size = scene.environmentSize;
	return SampleCubeBilinear<glm::vec3>(CubeFromWorld(direction),
	                                     size,
	                                     [&](int face, int x, int y)
	                                     {
											 return scene
											     .environment[(size_t(face) * size + y) * size + x];
										 });
}

// Same tone map + gamma as shaders/glsl/forward.frag, so kernels can be compared.
CR_HD inline uint32_t PtToPixel(glm::vec3 c, float exposure)
{
	c *= exposure;
	c = c / (1.0f + c);
	c = glm::pow(c, glm::vec3(1.0f / 2.2f));
	auto byte = [](float v) { return uint32_t(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
	return byte(c.r) | (byte(c.g) << 8) | (byte(c.b) << 16) | 0xff000000u; // RGBA8 in memory
}

// Point light falloff, identical to forward.frag.
CR_HD inline float PtPointAttenuation(float dist, float range)
{
	float window = std::clamp(1.0f - std::pow(dist / range, 4.0f), 0.0f, 1.0f);
	return window * window / (dist * dist + 1.0f);
}

// Bilinear filtering with repeat wrapping, colour converted from sRGB, alpha linear.
CR_HD inline glm::vec4 PtSampleTexture(const PtSceneView& scene,
                                       const PtTexture& image,
                                       glm::vec2 uv)
{
	float x = uv.x * image.width - 0.5f, y = uv.y * image.height - 0.5f;
	float fx = std::floor(x), fy = std::floor(y);
	float tx = x - fx, ty = y - fy;
	auto texel = [&](int ix, int iy)
	{
		ix = ((ix % image.width) + image.width) % image.width;
		iy = ((iy % image.height) + image.height) % image.height;
		const uint8_t* p = &image.rgba[(size_t(iy) * image.width + ix) * 4];
		return glm::vec4(scene.srgbToLinear[p[0]],
		                 scene.srgbToLinear[p[1]],
		                 scene.srgbToLinear[p[2]],
		                 p[3] / 255.0f);
	};
	int ix = int(fx), iy = int(fy);
	return glm::mix(glm::mix(texel(ix, iy), texel(ix + 1, iy), tx),
	                glm::mix(texel(ix, iy + 1), texel(ix + 1, iy + 1), tx),
	                ty);
}

// BRDF value: Lambert + normalized modified Phong, f = kd/pi + ks (n+2)/(2pi) cos^n(R, wi).
CR_HD inline glm::vec3 PtEval(const PtMaterial& m,
                              const glm::vec3& albedo,
                              const glm::vec3& n,
                              const glm::vec3& wo,
                              const glm::vec3& wi)
{
	glm::vec3 f = albedo * glm::one_over_pi<float>();
	if (m.diffuseProbability < 1.0f)
	{
		glm::vec3 r = glm::reflect(-wo, n);
		float cosR = glm::dot(r, wi);
		if (cosR > 0.0f)
		{
			f += m.specular * (m.shininess + 2.0f) * glm::one_over_two_pi<float>()
			     * std::pow(cosR, m.shininess);
		}
	}
	return f;
}

// Pdf of the lobe mixture used for sampling (one-sample estimator over both lobes: unbiased).
CR_HD inline float PtPdf(const PtMaterial& m,
                         const glm::vec3& n,
                         const glm::vec3& wo,
                         const glm::vec3& wi)
{
	float pdf = m.diffuseProbability * CosineHemispherePdf(std::max(glm::dot(n, wi), 0.0f));
	if (m.diffuseProbability < 1.0f)
	{
		pdf += (1.0f - m.diffuseProbability)
		       * PhongLobePdf(glm::dot(glm::reflect(-wo, n), wi), m.shininess);
	}
	return pdf;
}

// Surface alpha: material opacity x diffuse texture alpha.
CR_HD inline float PtAlpha(const PtSceneView& scene, const PtMaterial& mat, glm::vec2 uv)
{
	return mat.diffuseTexture >= 0
			   ? mat.opacity * PtSampleTexture(scene, scene.textures[mat.diffuseTexture], uv).a
			   : mat.opacity;
}

// Fraction of light reaching the end of a shadow ray when the scene has blended surfaces: they let
// (1 - alpha) through. Opaque, cut-out and glass surfaces block (glass is a delta lobe: its light
// arrives as caustics, found by BSDF sampling).
CR_HD inline float PtShadowVisibility(const PtSceneView& scene, Ray ray)
{
	float visibility = 1.0f;
	for (int i = 0; i < 16 && visibility > 0.0f; ++i)
	{
		Hit hit;
		if (!TraverseBvh<false>(scene.bvh, ray, hit))
		{
			return visibility;
		}
		const PtTriangle& tri = scene.triangles[hit.triangle];
		const PtMaterial& mat = scene.materials[tri.material];
		if (!mat.blend || mat.transmission > 0.0f)
		{
			return 0.0f;
		}
		float w = 1.0f - hit.u - hit.v;
		visibility *= 1.0f
		              - std::clamp(PtAlpha(scene,
		                                   mat,
		                                   tri.uv0 * w + tri.uv1 * hit.u + tri.uv2 * hit.v),
		                           0.0f,
		                           1.0f);
		ray.origin += ray.direction * (hit.t + scene.epsilon);
		ray.tMax -= hit.t + scene.epsilon;
		if (ray.tMax <= 0.0f)
		{
			return visibility;
		}
	}
	return 0.0f;
}

// MIS weight of the strategy with density a against the one with density b (power heuristic).
CR_HD inline float PtMisWeight(float a, float b)
{
	const float r = b / a;
	return 1.0f / (1.0f + r * r);
}

// Smooth dielectric: picks reflection (probability = Fresnel) or refraction. `n` faces the incoming
// side (wo). Returns false if the new direction is not usable.
CR_HD inline bool PtSampleDielectric(const PtMaterial& mat,
                                     bool entering,
                                     const glm::vec3& n,
                                     const glm::vec3& ng,
                                     const glm::vec3& wo,
                                     float u,
                                     glm::vec3& wi,
                                     bool& refracted)
{
	const float eta = entering ? 1.0f / mat.ior : mat.ior; // n1 / n2
	const float cosI = std::min(glm::dot(n, wo), 1.0f);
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
	refracted = u >= fresnel;
	wi = refracted ? glm::normalize(-wo * eta + n * (eta * cosI - cosT)) : glm::reflect(-wo, n);
	const float side = glm::dot(ng, wi);
	return refracted ? side < 0.0f : side > 0.0f;
}

// Radiance along one camera ray.
CR_HD inline glm::vec3 PtTracePath(const PtSceneView& scene, Ray ray, Pcg32& rng)
{
	glm::vec3 radiance(0.0f);
	glm::vec3 throughput(1.0f);
	// BSDF pdf of the current ray, for the MIS weight of an escape. 0: the environment was not sampled
	// for it (camera ray, glass), so the escape counts fully.
	float bsdfPdf = 0.0f;

	for (int bounce = 0; bounce < kPtMaxBounces; ++bounce)
	{
		Hit hit;
		if (!TraverseBvh<false>(scene.bvh, ray, hit))
		{
			glm::vec3 sky = PtSky(scene, ray.direction);
			if (scene.environmentCdf && bsdfPdf > 0.0f)
			{
				sky *= PtMisWeight(bsdfPdf,
				                   EnvironmentPdf(scene.environmentCdf,
				                                  scene.environmentRes,
				                                  ray.direction));
			}
			radiance += throughput * sky;
			break;
		}

		const PtTriangle& tri = scene.triangles[hit.triangle];
		const PtMaterial& mat = scene.materials[tri.material];
		glm::vec3 position = ray.origin + ray.direction * hit.t;
		float w = 1.0f - hit.u - hit.v;
		glm::vec2 uv = tri.uv0 * w + tri.uv1 * hit.u + tri.uv2 * hit.v;
		glm::vec3 albedo = mat.diffuse;
		float alpha = mat.opacity;
		if (mat.diffuseTexture >= 0)
		{
			glm::vec4 texel = PtSampleTexture(scene, scene.textures[mat.diffuseTexture], uv);
			albedo *= glm::vec3(texel);
			alpha *= texel.a;
		}

		// Cut-out transparency: continue the ray unchanged. Blended surfaces let (1 - alpha) of the
		// paths through, which averages to the same see-through as the raster kernels' alpha blending.
		if (mat.blend ? rng.NextFloat() >= alpha : mat.opacity < 0.5f)
		{
			ray.origin = position + ray.direction * scene.epsilon;
			continue;
		}

		// Emission is only found by hitting it (no area light sampling), so it is counted on every hit.
		radiance += throughput * mat.emissive;

		// Orient both normals towards the side the ray came from.
		glm::vec3 wo = -ray.direction;
		glm::vec3 ng = tri.geometricNormal;
		glm::vec3 n = glm::normalize(tri.n0 * w + tri.n1 * hit.u + tri.n2 * hit.v);
		if (glm::dot(ng, wo) < 0.0f)
		{
			ng = -ng;
		}
		if (glm::dot(n, ng) < 0.0f)
		{
			n = -n;
		}
		glm::vec3 origin = position + ng * scene.epsilon;

		// Glass: a delta lobe taken with probability `transmission` (no light sampling for it).
		if (mat.transmission > 0.0f
		    && (mat.transmission >= 1.0f || rng.NextFloat() < mat.transmission))
		{
			const bool entering = glm::dot(tri.geometricNormal, ray.direction) < 0.0f;
			glm::vec3 wi;
			bool refracted = false;
			if (!PtSampleDielectric(mat, entering, n, ng, wo, rng.NextFloat(), wi, refracted))
			{
				break;
			}
			if (refracted)
			{
				throughput *= mat.tint;
				origin = position - ng * scene.epsilon;
			}
			if (PtMaxComponent(throughput) <= 0.0f)
			{
				break;
			}
			if (bounce >= kPtRouletteStart)
			{
				float survive = std::min(PtMaxComponent(throughput), 0.95f);
				if (rng.NextFloat() >= survive)
				{
					break;
				}
				throughput /= survive;
			}
			ray = {origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
			bsdfPdf = 0.0f;
			continue;
		}

		// Next-event estimation for delta lights (they can never be hit by a sampled ray).
		for (uint32_t l = 0; l < scene.lightCount; ++l)
		{
			const Light& light = scene.lights[l];
			glm::vec3 wi;
			glm::vec3 li = light.color * light.intensity;
			Ray shadow{origin, {}, 0.0f, std::numeric_limits<float>::infinity()};
			if (light.type == LightType::Directional)
			{
				wi = -glm::normalize(light.direction);
			}
			else
			{
				glm::vec3 toLight = light.position - origin;
				float dist = glm::length(toLight);
				wi = toLight / dist;
				li *= PtPointAttenuation(dist, light.range);
				shadow.tMax = dist;
			}
			float cosTheta = glm::dot(n, wi);
			if (cosTheta <= 0.0f || glm::dot(ng, wi) <= 0.0f || PtMaxComponent(li) <= 0.0f)
			{
				continue;
			}
			shadow.direction = wi;
			if (light.castShadows)
			{
				if (scene.hasTranslucent)
				{
					li *= PtShadowVisibility(scene, shadow);
					if (PtMaxComponent(li) <= 0.0f)
					{
						continue;
					}
				}
				else
				{
					Hit unused;
					if (TraverseBvh<true>(scene.bvh, shadow, unused))
					{
						continue;
					}
				}
			}
			radiance += throughput * PtEval(mat, albedo, n, wo, wi) * li * cosTheta;
		}

		// Next-event estimation for the environment.
		if (scene.environmentCdf)
		{
			const float u0 = rng.NextFloat();
			const glm::vec2 u = rng.NextFloat2();
			float lightPdf = 0.0f;
			const glm::vec3 wi = SampleEnvironment(scene.environmentCdf,
			                                       scene.environmentRes,
			                                       u0,
			                                       u.x,
			                                       u.y,
			                                       lightPdf);
			const float cosTheta = glm::dot(n, wi);
			if (lightPdf > 0.0f && cosTheta > 0.0f && glm::dot(ng, wi) > 0.0f)
			{
				// shortcut: shadow rays are blocked by cut-out (opacity < 0.5) and blended glass
				// surfaces that path rays can pass, so sky light behind them comes out too dark; give
				// this ray its own visibility rule if a scene needs it.
				const Ray shadow{origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
				float visibility = 0.0f;
				if (scene.hasTranslucent)
				{
					visibility = PtShadowVisibility(scene, shadow);
				}
				else
				{
					Hit unused;
					visibility = TraverseBvh<true>(scene.bvh, shadow, unused) ? 0.0f : 1.0f;
				}
				if (visibility > 0.0f)
				{
					const float weight = PtMisWeight(lightPdf, PtPdf(mat, n, wo, wi));
					radiance += throughput * PtEval(mat, albedo, n, wo, wi) * PtSky(scene, wi)
					            * (visibility * cosTheta * weight / lightPdf);
				}
			}
		}

		// Sample the next direction from the lobe mixture.
		bool diffuseLobe = rng.NextFloat() < mat.diffuseProbability;
		glm::vec3 axis = diffuseLobe ? n : glm::reflect(-wo, n);
		glm::vec3 local = diffuseLobe ? SampleCosineHemisphere(rng.NextFloat2())
		                              : SamplePhongLobe(rng.NextFloat2(), mat.shininess);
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
		if (bounce >= kPtRouletteStart)
		{
			float survive = std::min(PtMaxComponent(throughput), 0.95f);
			if (rng.NextFloat() >= survive)
			{
				break;
			}
			throughput /= survive;
		}
		bsdfPdf = pdf;
		ray = {origin, wi, 0.0f, std::numeric_limits<float>::infinity()};
	}
	return radiance;
}

// Adds sample number `sampleIndex` of pixel (x, y) to `accum` and returns the tone-mapped average.
CR_HD inline uint32_t PtShadePixel(const PtSceneView& scene,
                                   const PtView& view,
                                   int x,
                                   int y,
                                   uint32_t sampleIndex,
                                   glm::vec3& accum)
{
	const auto pixel = uint32_t(y * view.width + x);
	Pcg32 rng(pixel, sampleIndex); // one stream per (pixel, sample): deterministic
	glm::vec2 jitter = rng.NextFloat2();
	glm::vec2 ndc((x + jitter.x) / view.width * 2.0f - 1.0f,
	              1.0f - (y + jitter.y) / view.height * 2.0f);
	Ray ray{view.position, glm::normalize(view.forward + ndc.x * view.right + ndc.y * view.up)};

	glm::vec3 l = PtTracePath(scene, ray, rng);
	// shortcut: NaN/inf samples (numerical failures) are dropped; log them if they ever show up.
	// x - x == 0 only for finite x (std::isfinite is host-only in CUDA device code with MSVC).
	if (l.x - l.x == 0.0f && l.y - l.y == 0.0f && l.z - l.z == 0.0f)
	{
		accum += l;
	}
	return PtToPixel(accum * (1.0f / float(sampleIndex + 1)), scene.exposure);
}

} // namespace cr
