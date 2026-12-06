#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"

#include <glm/vec3.hpp>

#include <cstdint>
#include <limits>
#include <vector>

namespace cr
{

struct Ray
{
	glm::vec3 Origin{0.0f};
	glm::vec3 Direction{0.0f, 0.0f, -1.0f};
	float TMin = 0.0f;
	float TMax = std::numeric_limits<float>::infinity();
};

// Flattened BVH, as traversed by cr::TraverseBvh (cr/BvhTraversal.h) on CPU and GPU.
struct BvhNode
{
	glm::vec3 BoundsMin;
	u32 LeftOrFirst; // inner node: index of the left child (right = left + 1); leaf: first triangle
	glm::vec3 BoundsMax;
	u32 Count; // 0 for inner nodes, triangle count for leaves
};
// Stored in leaf order for cache locality.
struct BvhTriangle
{
	glm::vec3 V0, Edge1, Edge2;
	u32 Id; // original index
};

struct Hit
{
	float T = std::numeric_limits<float>::infinity();
	float U = 0.0f, V = 0.0f;  // barycentrics of vertex 1 and 2
	u32 Triangle = UINT32_MAX; // index in the array given to Build()
	bool IsValid() const { return Triangle != UINT32_MAX; }
};

// Bounding volume hierarchy over triangles, built with the binned surface area heuristic.
class CR_API TriangleBvh
{
public:
	// positions: 3 vertices per triangle, in the space rays will be traced in.
	void Build(const std::vector<glm::vec3>& inPositions);

	bool Intersect(const Ray& inRay, Hit& outHit) const; // closest hit in [tMin, tMax]
	bool Occluded(const Ray& inRay) const;               // any hit in [tMin, tMax]

	usize TriangleCount() const { return BvhTriangles.size(); }
	usize NodeCount() const { return BvhNodes.size(); }
	// Flat arrays, e.g. to copy the tree to a GPU.
	const std::vector<BvhNode>& Nodes() const { return BvhNodes; }
	const std::vector<BvhTriangle>& Triangles() const { return BvhTriangles; }

private:
	std::vector<BvhNode> BvhNodes;
	std::vector<BvhTriangle> BvhTriangles;
};

} // namespace cr
