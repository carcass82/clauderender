#pragma once

#include "cr/Bvh.h"
#include "cr/HostDevice.h"
#include "cr/Types.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cr
{

// A TriangleBvh as plain pointers: the same traversal runs on the CPU and in CUDA kernels.
struct BvhView
{
	const BvhNode* Nodes = nullptr;
	const BvhTriangle* Triangles = nullptr;
	u32 NodeCount = 0;
};

// Entry distance of the ray into the box, or infinity if it misses within [tMin, tMax].
CR_HD inline float IntersectAabb(const glm::vec3& inBmin,
                                 const glm::vec3& inBmax,
                                 const glm::vec3& inOrigin,
                                 const glm::vec3& inVDir,
                                 float inTMin,
                                 float inTMax)
{
	glm::vec3 t0 = (inBmin - inOrigin) * inVDir;
	glm::vec3 t1 = (inBmax - inOrigin) * inVDir;
	glm::vec3 tNear = glm::min(t0, t1), tFar = glm::max(t0, t1);
	float enter = std::max(std::max(tNear.x, tNear.y), std::max(tNear.z, inTMin));
	float exit = std::min(std::min(tFar.x, tFar.y), std::min(tFar.z, inTMax));
	return enter <= exit ? enter : std::numeric_limits<float>::infinity();
}

// Closest hit (AnyHit = false) or any hit (AnyHit = true) in [ray.tMin, ray.tMax].
template<bool AnyHit>
CR_HD bool TraverseBvh(const BvhView& inBvh, const Ray& inRay, Hit& outHit)
{
	if (inBvh.NodeCount == 0)
	{
		return false;
	}
	const glm::vec3 invDir = 1.0f / inRay.Direction;
	float tMax = inRay.TMax;
	bool found = false;

	// shortcut: fixed-size stack, SAH trees deeper than 128 levels would overflow; switch to a vector if ever hit.
	u32 stack[128];
	int sp = 0;
	u32 nodeIndex = 0;
	if (IntersectAabb(inBvh.Nodes[0].BoundsMin, inBvh.Nodes[0].BoundsMax, inRay.Origin, invDir, inRay.TMin, tMax)
	    == std::numeric_limits<float>::infinity())
	{
		return false;
	}

	while (true)
	{
		const BvhNode& node = inBvh.Nodes[nodeIndex];
		if (node.Count > 0)
		{
			for (u32 i = node.LeftOrFirst; i < node.LeftOrFirst + node.Count; ++i)
			{
				// Möller–Trumbore.
				const BvhTriangle& tri = inBvh.Triangles[i];
				glm::vec3 p = glm::cross(inRay.Direction, tri.Edge2);
				float det = glm::dot(tri.Edge1, p);
				if (std::abs(det) < 1e-12f)
				{
					continue;
				}
				float invDet = 1.0f / det;
				glm::vec3 s = inRay.Origin - tri.V0;
				float u = glm::dot(s, p) * invDet;
				if (u < 0.0f || u > 1.0f)
				{
					continue;
				}
				glm::vec3 q = glm::cross(s, tri.Edge1);
				float v = glm::dot(inRay.Direction, q) * invDet;
				if (v < 0.0f || u + v > 1.0f)
				{
					continue;
				}
				float t = glm::dot(tri.Edge2, q) * invDet;
				if (t < inRay.TMin || t > tMax)
				{
					continue;
				}
				if constexpr (AnyHit)
				{
					return true;
				}
				tMax = t;
				outHit = {t, u, v, tri.Id};
				found = true;
			}
		}
		else
		{
			// Visit the nearer child first, push the farther one.
			u32 a = node.LeftOrFirst, b = a + 1;
			float ta = IntersectAabb(inBvh.Nodes[a].BoundsMin,
			                         inBvh.Nodes[a].BoundsMax,
			                         inRay.Origin,
			                         invDir,
			                         inRay.TMin,
			                         tMax);
			float tb = IntersectAabb(inBvh.Nodes[b].BoundsMin,
			                         inBvh.Nodes[b].BoundsMax,
			                         inRay.Origin,
			                         invDir,
			                         inRay.TMin,
			                         tMax);
			if (tb < ta)
			{
				u32 ti = a;
				a = b;
				b = ti;
				float tf = ta;
				ta = tb;
				tb = tf;
			}
			constexpr float kMISS = std::numeric_limits<float>::infinity();
			if (ta != kMISS)
			{
				if (tb != kMISS)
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
