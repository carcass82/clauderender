#pragma once

#include "cr/Bvh.h"
#include "cr/HostDevice.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cr
{

// A TriangleBvh as plain pointers: the same traversal runs on the CPU and in CUDA kernels.
struct BvhView
{
	const BvhNode* nodes = nullptr;
	const BvhTriangle* triangles = nullptr;
	uint32_t nodeCount = 0;
};

// Entry distance of the ray into the box, or infinity if it misses within [tMin, tMax].
CR_HD inline float IntersectAabb(const glm::vec3& bmin,
                                 const glm::vec3& bmax,
                                 const glm::vec3& origin,
                                 const glm::vec3& invDir,
                                 float tMin,
                                 float tMax)
{
	glm::vec3 t0 = (bmin - origin) * invDir;
	glm::vec3 t1 = (bmax - origin) * invDir;
	glm::vec3 tNear = glm::min(t0, t1), tFar = glm::max(t0, t1);
	float enter = std::max(std::max(tNear.x, tNear.y), std::max(tNear.z, tMin));
	float exit = std::min(std::min(tFar.x, tFar.y), std::min(tFar.z, tMax));
	return enter <= exit ? enter : std::numeric_limits<float>::infinity();
}

// Closest hit (AnyHit = false) or any hit (AnyHit = true) in [ray.tMin, ray.tMax].
template<bool AnyHit>
CR_HD bool TraverseBvh(const BvhView& bvh, const Ray& ray, Hit& hit)
{
	if (bvh.nodeCount == 0)
	{
		return false;
	}
	const glm::vec3 invDir = 1.0f / ray.direction;
	float tMax = ray.tMax;
	bool found = false;

	// shortcut: fixed-size stack, SAH trees deeper than 128 levels would overflow; switch to a vector if ever hit.
	uint32_t stack[128];
	int sp = 0;
	uint32_t nodeIndex = 0;
	if (IntersectAabb(bvh.nodes[0].boundsMin,
	                  bvh.nodes[0].boundsMax,
	                  ray.origin,
	                  invDir,
	                  ray.tMin,
	                  tMax)
	    == std::numeric_limits<float>::infinity())
	{
		return false;
	}

	while (true)
	{
		const BvhNode& node = bvh.nodes[nodeIndex];
		if (node.count > 0)
		{
			for (uint32_t i = node.leftOrFirst; i < node.leftOrFirst + node.count; ++i)
			{
				// Möller–Trumbore.
				const BvhTriangle& tri = bvh.triangles[i];
				glm::vec3 p = glm::cross(ray.direction, tri.edge2);
				float det = glm::dot(tri.edge1, p);
				if (std::abs(det) < 1e-12f)
				{
					continue;
				}
				float invDet = 1.0f / det;
				glm::vec3 s = ray.origin - tri.v0;
				float u = glm::dot(s, p) * invDet;
				if (u < 0.0f || u > 1.0f)
				{
					continue;
				}
				glm::vec3 q = glm::cross(s, tri.edge1);
				float v = glm::dot(ray.direction, q) * invDet;
				if (v < 0.0f || u + v > 1.0f)
				{
					continue;
				}
				float t = glm::dot(tri.edge2, q) * invDet;
				if (t < ray.tMin || t > tMax)
				{
					continue;
				}
				if constexpr (AnyHit)
				{
					return true;
				}
				tMax = t;
				hit = {t, u, v, tri.id};
				found = true;
			}
		}
		else
		{
			// Visit the nearer child first, push the farther one.
			uint32_t a = node.leftOrFirst, b = a + 1;
			float ta = IntersectAabb(bvh.nodes[a].boundsMin,
			                         bvh.nodes[a].boundsMax,
			                         ray.origin,
			                         invDir,
			                         ray.tMin,
			                         tMax);
			float tb = IntersectAabb(bvh.nodes[b].boundsMin,
			                         bvh.nodes[b].boundsMax,
			                         ray.origin,
			                         invDir,
			                         ray.tMin,
			                         tMax);
			if (tb < ta)
			{
				uint32_t ti = a;
				a = b;
				b = ti;
				float tf = ta;
				ta = tb;
				tb = tf;
			}
			constexpr float kMiss = std::numeric_limits<float>::infinity();
			if (ta != kMiss)
			{
				if (tb != kMiss)
				{
					stack[sp++] = b;
				}
				nodeIndex = a;
				continue;
			}
		}
		if (sp == 0)
		{
			break;
		}
		nodeIndex = stack[--sp];
	}
	return found;
}

} // namespace cr
