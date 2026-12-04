#pragma once

#include "cr/Platform.h"

#include <glm/vec3.hpp>

#include <cstdint>
#include <limits>
#include <vector>

namespace cr {

struct Ray {
    glm::vec3 origin{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    float tMin = 0.0f;
    float tMax = std::numeric_limits<float>::infinity();
};

// Flattened BVH, as traversed by cr::TraverseBvh (cr/BvhTraversal.h) on CPU and GPU.
struct BvhNode {
    glm::vec3 boundsMin;
    uint32_t leftOrFirst;   // inner node: index of the left child (right = left + 1); leaf: first triangle
    glm::vec3 boundsMax;
    uint32_t count;         // 0 for inner nodes, triangle count for leaves
};
// Stored in leaf order for cache locality.
struct BvhTriangle {
    glm::vec3 v0, edge1, edge2;
    uint32_t id;   // original index
};

struct Hit {
    float t = std::numeric_limits<float>::infinity();
    float u = 0.0f, v = 0.0f;              // barycentrics of vertex 1 and 2
    uint32_t triangle = UINT32_MAX;        // index in the array given to Build()
    bool IsValid() const { return triangle != UINT32_MAX; }
};

// Bounding volume hierarchy over triangles, built with the binned surface area heuristic.
class CR_API TriangleBvh {
public:
    // positions: 3 vertices per triangle, in the space rays will be traced in.
    void Build(const std::vector<glm::vec3>& positions);

    bool Intersect(const Ray& ray, Hit& hit) const;   // closest hit in [tMin, tMax]
    bool Occluded(const Ray& ray) const;              // any hit in [tMin, tMax]

    size_t TriangleCount() const { return m_triangles.size(); }
    size_t NodeCount() const { return m_nodes.size(); }
    // Flat arrays, e.g. to copy the tree to a GPU.
    const std::vector<BvhNode>& Nodes() const { return m_nodes; }
    const std::vector<BvhTriangle>& Triangles() const { return m_triangles; }

private:
    std::vector<BvhNode> m_nodes;
    std::vector<BvhTriangle> m_triangles;
};

} // namespace cr
