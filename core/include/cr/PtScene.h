#pragma once

#include "cr/Bvh.h"
#include "cr/PathTracing.h"
#include "cr/Platform.h"
#include "cr/Scene.h"

#include <vector>

namespace cr
{

// A Scene prepared for path tracing (host memory): world-space triangles in a BVH, converted
// materials, texture views and the sRGB table. GPU kernels copy these arrays to device memory.
struct CR_API PtScene
{
	const Scene* scene = nullptr; // lights are read from it every frame
	TriangleBvh bvh;
	std::vector<PtTriangle> triangles;
	std::vector<PtMaterial> materials;
	std::vector<PtTexture> textures;   // point into scene->images
	std::vector<float> srgbToLinear;   // 256 entries
	std::vector<float> environmentCdf; // empty without an environment to sample
	glm::vec3 background{0.0f};        // black unless the scene sets one
	float epsilon = 1e-4f;
	bool hasTranslucent = false; // some material is blended (shadow rays look through it)

	void Build(const Scene& scene);
	PtSceneView HostView() const; // pointers into the vectors above (CPU tracing)
};

} // namespace cr
