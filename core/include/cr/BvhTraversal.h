#pragma once

#include "cr/Bvh.h"
#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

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
CR_HD inline float IntersectAabb(
	const cr::Float3& inBmin, const cr::Float3& inBmax, const cr::Float3& inOrigin, const cr::Float3& inVDir, float inTMin, float inTMax)
{
	cr::Float3 t0 = (inBmin - inOrigin) * inVDir;
	cr::Float3 t1 = (inBmax - inOrigin) * inVDir;
	cr::Float3 tNear = cr::Min(t0, t1), tFar = cr::Max(t0, t1);
	float enter = cr::Max(cr::Max(tNear.x, tNear.y), cr::Max(tNear.z, inTMin));
	float exit = cr::Min(cr::Min(tFar.x, tFar.y), cr::Min(tFar.z, inTMax));
	return enter <= exit ? enter : cr::Infinity<float>();
}

// Closest hit (AnyHit = false) or any hit (AnyHit = true) in [ray.tMin, ray.tMax].
template<bool AnyHit>
CR_HD bool TraverseBvh(const BvhView& inBvh, const Ray& inRay, Hit& outHit)
{
	if (inBvh.NodeCount == 0)
	{
		return false;
	}
	const cr::Float3 invDir = 1.0f / inRay.Direction;
	float tMax = inRay.TMax;
	bool found = false;

	// shortcut: fixed-size stack, SAH trees deeper than 128 levels would overflow; switch to a vector if ever hit.
	u32 stack[128];
	int sp = 0;
	u32 nodeIndex = 0;
	if (IntersectAabb(inBvh.Nodes[0].BoundsMin, inBvh.Nodes[0].BoundsMax, inRay.Origin, invDir, inRay.TMin, tMax) == cr::Infinity<float>())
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
				cr::Float3 p = cr::Cross(inRay.Direction, tri.Edge2);
				float det = cr::Dot(tri.Edge1, p);
				if (cr::Abs(det) < 1e-12f)
				{
					continue;
				}
				float invDet = 1.0f / det;
				cr::Float3 s = inRay.Origin - tri.V0;
				float u = cr::Dot(s, p) * invDet;
				if (u < 0.0f || u > 1.0f)
				{
					continue;
				}
				cr::Float3 q = cr::Cross(s, tri.Edge1);
				float v = cr::Dot(inRay.Direction, q) * invDet;
				if (v < 0.0f || u + v > 1.0f)
				{
					continue;
				}
				float t = cr::Dot(tri.Edge2, q) * invDet;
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
			float ta = IntersectAabb(inBvh.Nodes[a].BoundsMin, inBvh.Nodes[a].BoundsMax, inRay.Origin, invDir, inRay.TMin, tMax);
			float tb = IntersectAabb(inBvh.Nodes[b].BoundsMin, inBvh.Nodes[b].BoundsMax, inRay.Origin, invDir, inRay.TMin, tMax);
			if (tb < ta)
			{
				u32 ti = a;
				a = b;
				b = ti;
				float tf = ta;
				ta = tb;
				tb = tf;
			}
			constexpr float kMISS = cr::Infinity<float>();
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
