#include "cr/Bvh.h"
#include "cr/BvhTraversal.h"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace cr {

namespace {

constexpr int kBins = 12;
constexpr uint32_t kMaxLeafSize = 4;    // preferred leaf size
constexpr uint32_t kForceLeafSize = 16; // larger nodes are always split

struct Aabb {
    glm::vec3 min{std::numeric_limits<float>::infinity()};
    glm::vec3 max{-std::numeric_limits<float>::infinity()};

    void Grow(const glm::vec3& p) { min = glm::min(min, p); max = glm::max(max, p); }
    void Grow(const Aabb& b) { min = glm::min(min, b.min); max = glm::max(max, b.max); }
    float Area() const
    {
        glm::vec3 e = max - min;
        return e.x < 0.0f ? 0.0f : e.x * e.y + e.y * e.z + e.z * e.x;
    }
};

struct BuildTriangle {
    Aabb bounds;
    glm::vec3 centroid;
};

struct Builder {
    const std::vector<BuildTriangle>& tris;
    std::vector<uint32_t>& order;   // triangle indices, partitioned in place

    struct Result {
        Aabb bounds;
        bool leaf = true;
        uint32_t mid = 0;
    };

    // Decides how to split order[first, first + count).
    Result Split(uint32_t first, uint32_t count) const
    {
        Result r;
        Aabb centroids;
        for (uint32_t i = first; i < first + count; ++i) {
            r.bounds.Grow(tris[order[i]].bounds);
            centroids.Grow(tris[order[i]].centroid);
        }
        if (count <= 2) return r;

        // Binned SAH on every axis: cost = area(left) * n(left) + area(right) * n(right).
        float bestCost = std::numeric_limits<float>::infinity();
        int bestAxis = -1, bestBin = 0;
        for (int axis = 0; axis < 3; ++axis) {
            float lo = centroids.min[axis], extent = centroids.max[axis] - lo;
            if (extent <= 0.0f) continue;
            std::array<Aabb, kBins> bins;
            std::array<uint32_t, kBins> counts{};
            float scale = kBins / extent;
            for (uint32_t i = first; i < first + count; ++i) {
                const BuildTriangle& t = tris[order[i]];
                int b = std::min(kBins - 1, int((t.centroid[axis] - lo) * scale));
                bins[b].Grow(t.bounds);
                counts[b]++;
            }
            // Sweep from the right to get the right-side areas, then from the left.
            std::array<float, kBins - 1> rightArea;
            std::array<uint32_t, kBins - 1> rightCount;
            Aabb acc;
            uint32_t n = 0;
            for (int b = kBins - 1; b > 0; --b) {
                acc.Grow(bins[b]);
                n += counts[b];
                rightArea[b - 1] = acc.Area();
                rightCount[b - 1] = n;
            }
            acc = {};
            n = 0;
            for (int b = 0; b < kBins - 1; ++b) {
                acc.Grow(bins[b]);
                n += counts[b];
                float cost = acc.Area() * float(n) + rightArea[b] * float(rightCount[b]);
                if (n > 0 && rightCount[b] > 0 && cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestBin = b;
                }
            }
        }

        float leafCost = r.bounds.Area() * float(count);
        bool splitWorthIt = bestAxis >= 0 && bestCost < leafCost;
        if (!splitWorthIt && count <= kMaxLeafSize) return r;
        if (!splitWorthIt && count <= kForceLeafSize && bestAxis < 0) return r;

        auto begin = order.begin() + first, end = begin + count;
        if (bestAxis >= 0) {
            float lo = centroids.min[bestAxis];
            float scale = kBins / (centroids.max[bestAxis] - lo);
            auto midIt = std::partition(begin, end, [&](uint32_t id) {
                return std::min(kBins - 1, int((tris[id].centroid[bestAxis] - lo) * scale)) <= bestBin;
            });
            r.mid = uint32_t(midIt - order.begin());
        } else {
            // All centroids coincide: split the list in half.
            r.mid = first + count / 2;
        }
        r.leaf = false;
        return r;
    }
};

} // namespace

void TriangleBvh::Build(const std::vector<glm::vec3>& positions)
{
    const auto count = uint32_t(positions.size() / 3);
    m_nodes.clear();
    m_triangles.clear();
    if (count == 0) return;

    std::vector<BuildTriangle> tris(count);
    std::vector<uint32_t> order(count);
    for (uint32_t i = 0; i < count; ++i) {
        for (int k = 0; k < 3; ++k) tris[i].bounds.Grow(positions[i * 3 + k]);
        tris[i].centroid = (tris[i].bounds.min + tris[i].bounds.max) * 0.5f;
        order[i] = i;
    }

    Builder builder{tris, order};
    m_nodes.reserve(size_t(count) * 2);
    m_nodes.push_back({});

    // Iterative build with an explicit stack of (node index, first, count).
    struct Task { uint32_t node, first, count; };
    std::vector<Task> stack{{0, 0, count}};
    while (!stack.empty()) {
        Task task = stack.back();
        stack.pop_back();
        Builder::Result split = builder.Split(task.first, task.count);
        BvhNode& node = m_nodes[task.node];
        node.boundsMin = split.bounds.min;
        node.boundsMax = split.bounds.max;
        if (split.leaf) {
            node.leftOrFirst = task.first;
            node.count = task.count;
            continue;
        }
        auto left = uint32_t(m_nodes.size());
        node.leftOrFirst = left;
        node.count = 0;
        m_nodes.push_back({});   // `node` may dangle after this: not used below
        m_nodes.push_back({});
        stack.push_back({left + 1, split.mid, task.first + task.count - split.mid});
        stack.push_back({left, task.first, split.mid - task.first});
    }

    // Store triangles in leaf order, with precomputed edges.
    m_triangles.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t id = order[i];
        const glm::vec3& v0 = positions[id * 3];
        m_triangles[i] = {v0, positions[id * 3 + 1] - v0, positions[id * 3 + 2] - v0, id};
    }
}

bool TriangleBvh::Intersect(const Ray& ray, Hit& hit) const
{
    return TraverseBvh<false>({m_nodes.data(), m_triangles.data(), uint32_t(m_nodes.size())}, ray, hit);
}

bool TriangleBvh::Occluded(const Ray& ray) const
{
    Hit unused;
    return TraverseBvh<true>({m_nodes.data(), m_triangles.data(), uint32_t(m_nodes.size())}, ray, unused);
}

} // namespace cr
