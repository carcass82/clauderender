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
	const Scene* Source = nullptr; // lights are read from it every frame
	TriangleBvh Bvh;
	std::vector<PtTriangle> Triangles;
	std::vector<PtMaterial> Materials;
	std::vector<PtTexture> Textures;   // point into scene->images
	std::vector<float> SrgbToLinear;   // 256 entries
	std::vector<float> EnvironmentCdf; // empty without an environment to sample
	glm::vec3 Background{0.0f};        // black unless the scene sets one
	float Epsilon = 1e-4f;
	bool HasTranslucent = false; // some material is blended (shadow rays look through it)

	void Build(const Scene& inScene);
	PtSceneView HostView() const; // pointers into the vectors above (CPU tracing)
};

} // namespace cr
