#include "cr/Bvh.h"
#include "cr/BvhTraversal.h"
#include "cr/Types.h"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace cr
{

namespace
{

constexpr int kBINS = 12;
constexpr u32 kMAX_LEAF_SIZE = 4;    // preferred leaf size
constexpr u32 kFORCE_LEAF_SIZE = 16; // larger nodes are always split

struct Aabb
{
	glm::vec3 Min{std::numeric_limits<float>::infinity()};
	glm::vec3 Max{-std::numeric_limits<float>::infinity()};

	void Grow(const glm::vec3& inP)
	{
		Min = glm::min(Min, inP);
		Max = glm::max(Max, inP);
	}
	void Grow(const Aabb& inB)
	{
		Min = glm::min(Min, inB.Min);
		Max = glm::max(Max, inB.Max);
	}
	float Area() const
	{
		glm::vec3 e = Max - Min;
		return e.x < 0.0f ? 0.0f : e.x * e.y + e.y * e.z + e.z * e.x;
	}
};

struct BuildTriangle
{
	Aabb Bounds;
	glm::vec3 Centroid;
};

struct Builder
{
	const std::vector<BuildTriangle>& Tris;
	std::vector<u32>& Order; // triangle indices, partitioned in place

	struct Result
	{
		Aabb Bounds;
		bool Leaf = true;
		u32 Mid = 0;
	};

	// Decides how to split order[first, first + count).
	Result Split(u32 inFirst, u32 inCount) const
	{
		Result r;
		Aabb centroids;
		for (u32 i = inFirst; i < inFirst + inCount; ++i)
		{
			r.Bounds.Grow(Tris[Order[i]].Bounds);
			centroids.Grow(Tris[Order[i]].Centroid);
		}
		if (inCount <= 2)
		{
			return r;
		}

		// Binned SAH on every axis: cost = area(left) * n(left) + area(right) * n(right).
		float bestCost = std::numeric_limits<float>::infinity();
		int bestAxis = -1, bestBin = 0;
		for (int axis = 0; axis < 3; ++axis)
		{
			float lo = centroids.Min[axis], extent = centroids.Max[axis] - lo;
			if (extent <= 0.0f)
			{
				continue;
			}
			std::array<Aabb, kBINS> bins;
			std::array<u32, kBINS> counts{};
			float scale = kBINS / extent;
			for (u32 i = inFirst; i < inFirst + inCount; ++i)
			{
				const BuildTriangle& t = Tris[Order[i]];
				int b = std::min(kBINS - 1, int((t.Centroid[axis] - lo) * scale));
				bins[b].Grow(t.Bounds);
				counts[b]++;
			}
			// Sweep from the right to get the right-side areas, then from the left.
			std::array<float, kBINS - 1> rightArea;
			std::array<u32, kBINS - 1> rightCount;
			Aabb acc;
			u32 n = 0;
			for (int b = kBINS - 1; b > 0; --b)
			{
				acc.Grow(bins[b]);
				n += counts[b];
				rightArea[b - 1] = acc.Area();
				rightCount[b - 1] = n;
			}
			acc = {};
			n = 0;
			for (int b = 0; b < kBINS - 1; ++b)
			{
				acc.Grow(bins[b]);
				n += counts[b];
				float cost = acc.Area() * float(n) + rightArea[b] * float(rightCount[b]);
				if (n > 0 && rightCount[b] > 0 && cost < bestCost)
				{
					bestCost = cost;
					bestAxis = axis;
					bestBin = b;
				}
			}
		}

		float leafCost = r.Bounds.Area() * float(inCount);
		bool splitWorthIt = bestAxis >= 0 && bestCost < leafCost;
		if (!splitWorthIt && inCount <= kMAX_LEAF_SIZE)
		{
			return r;
		}
		if (!splitWorthIt && inCount <= kFORCE_LEAF_SIZE && bestAxis < 0)
		{
			return r;
		}

		auto begin = Order.begin() + inFirst, end = begin + inCount;
		if (bestAxis >= 0)
		{
			float lo = centroids.Min[bestAxis];
			float scale = kBINS / (centroids.Max[bestAxis] - lo);
			auto midIt = std::partition(begin,
			                            end,
			                            [&](u32 inId)
			                            {
											return std::min(kBINS - 1, int((Tris[inId].Centroid[bestAxis] - lo) * scale))
				                                   <= bestBin;
										});
			r.Mid = u32(midIt - Order.begin());
		}
		else
		{
			// All centroids coincide: split the list in half.
			r.Mid = inFirst + inCount / 2;
		}
		r.Leaf = false;
		return r;
	}
};

} // namespace

void TriangleBvh::Build(const std::vector<glm::vec3>& inPositions)
{
	const auto count = u32(inPositions.size() / 3);
	BvhNodes.clear();
	BvhTriangles.clear();
	if (count == 0)
	{
		return;
	}

	std::vector<BuildTriangle> tris(count);
	std::vector<u32> order(count);
	for (u32 i = 0; i < count; ++i)
	{
		for (int k = 0; k < 3; ++k)
		{
			tris[i].Bounds.Grow(inPositions[i * 3 + k]);
		}
		tris[i].Centroid = (tris[i].Bounds.Min + tris[i].Bounds.Max) * 0.5f;
		order[i] = i;
	}

	Builder builder{tris, order};
	BvhNodes.reserve(usize(count) * 2);
	BvhNodes.push_back({});

	// Iterative build with an explicit stack of (node index, first, count).
	struct Task
	{
		u32 Node, First, Count;
	};
	std::vector<Task> stack{{0, 0, count}};
	while (!stack.empty())
	{
		Task task = stack.back();
		stack.pop_back();
		Builder::Result split = builder.Split(task.First, task.Count);
		BvhNode& node = BvhNodes[task.Node];
		node.BoundsMin = split.Bounds.Min;
		node.BoundsMax = split.Bounds.Max;
		if (split.Leaf)
		{
			node.LeftOrFirst = task.First;
			node.Count = task.Count;
			continue;
		}
		auto left = u32(BvhNodes.size());
		node.LeftOrFirst = left;
		node.Count = 0;
		BvhNodes.push_back({}); // `node` may dangle after this: not used below
		BvhNodes.push_back({});
		stack.push_back({left + 1, split.Mid, task.First + task.Count - split.Mid});
		stack.push_back({left, task.First, split.Mid - task.First});
	}

	// Store triangles in leaf order, with precomputed edges.
	BvhTriangles.resize(count);
	for (u32 i = 0; i < count; ++i)
	{
		u32 id = order[i];
		const glm::vec3& v0 = inPositions[id * 3];
		BvhTriangles[i] = {v0, inPositions[id * 3 + 1] - v0, inPositions[id * 3 + 2] - v0, id};
	}
}

bool TriangleBvh::Intersect(const Ray& inRay, Hit& outHit) const
{
	return TraverseBvh<false>({BvhNodes.data(), BvhTriangles.data(), u32(BvhNodes.size())}, inRay, outHit);
}

bool TriangleBvh::Occluded(const Ray& inRay) const
{
	Hit unused;
	return TraverseBvh<true>({BvhNodes.data(), BvhTriangles.data(), u32(BvhNodes.size())}, inRay, unused);
}

} // namespace cr
