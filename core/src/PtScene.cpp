#include "cr/PtScene.h"

#include "cr/Log.h"

#include <glm/mat3x3.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cr
{

void PtScene::Build(const Scene& s)
{
	scene = &s;
	hasTranslucent = false;
	triangles.clear();
	materials.clear();
	textures.clear();
	environmentCdf = BuildEnvironmentCdf(s.environment);
	std::vector<glm::vec3> positions;

	for (const Material& m : s.materials)
	{
		PtMaterial pm;
		pm.diffuse = m.diffuse;
		pm.specular = m.specular;
		pm.emissive = m.emissive;
		pm.shininess = std::max(m.shininess, 1.0f);
		pm.diffuseTexture = m.diffuseTexture;
		pm.opacity = m.opacity;
		pm.blend = m.blend;
		pm.transmission = m.transmission;
		pm.ior = m.ior;
		pm.tint = m.diffuse;
		hasTranslucent = hasTranslucent || m.blend;
		// Energy conservation: diffuse + specular reflectance must not exceed 1.
		float total = PtMaxComponent(pm.diffuse + pm.specular);
		if (total > 1.0f)
		{
			pm.diffuse /= total;
			pm.specular /= total;
		}
		float wd = PtLuminance(pm.diffuse), ws = PtLuminance(pm.specular);
		pm.diffuseProbability = wd + ws > 0.0f ? wd / (wd + ws) : 1.0f;
		materials.push_back(pm);
	}
	if (materials.empty())
	{
		materials.push_back({});
	}

	// Flatten every instance into world-space triangles.
	for (const MeshInstance& inst : s.instances)
	{
		const MeshData& mesh = s.meshes[inst.meshIndex];
		glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(inst.transform)));
		for (const SubMesh& sub : mesh.subMeshes)
		{
			int material = std::clamp(sub.materialIndex, 0, int(materials.size()) - 1);
			for (uint32_t i = sub.firstIndex; i + 2 < sub.firstIndex + sub.indexCount; i += 3)
			{
				const Vertex* v[3] = {&mesh.vertices[mesh.indices[i]],
				                      &mesh.vertices[mesh.indices[i + 1]],
				                      &mesh.vertices[mesh.indices[i + 2]]};
				glm::vec3 p[3];
				for (int k = 0; k < 3; ++k)
				{
					p[k] = glm::vec3(inst.transform * glm::vec4(v[k]->position, 1.0f));
				}
				glm::vec3 cross = glm::cross(p[1] - p[0], p[2] - p[0]);
				if (glm::dot(cross, cross) <= 0.0f)
				{
					continue; // degenerate: cannot be hit
				}

				PtTriangle t;
				t.n0 = glm::normalize(normalMatrix * v[0]->normal);
				t.n1 = glm::normalize(normalMatrix * v[1]->normal);
				t.n2 = glm::normalize(normalMatrix * v[2]->normal);
				t.uv0 = v[0]->uv;
				t.uv1 = v[1]->uv;
				t.uv2 = v[2]->uv;
				t.geometricNormal = glm::normalize(cross);
				t.material = material;
				triangles.push_back(t);
				positions.insert(positions.end(), {p[0], p[1], p[2]});
			}
		}
	}

	auto start = std::chrono::steady_clock::now();
	bvh.Build(positions);
	double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
	                .count();
	LogInfo("Path tracing: BVH over {} triangles, {} nodes, built in {:.1f} ms",
	        bvh.TriangleCount(),
	        bvh.NodeCount(),
	        ms);

	for (const Image& image : s.images)
	{
		textures.push_back({image.width, image.height, image.pixels.data()});
	}
	srgbToLinear.resize(256);
	for (int i = 0; i < 256; ++i)
	{
		float c = i / 255.0f;
		srgbToLinear[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
	}

	Bounds bounds = s.ComputeBounds();
	background = s.background.value_or(glm::vec3(0.0f));
	epsilon = bounds.IsValid() ? 1e-4f * std::max(1.0f, glm::length(bounds.Extent())) : 1e-4f;
}

PtSceneView PtScene::HostView() const
{
	PtSceneView v;
	v.bvh = {bvh.Nodes().data(), bvh.Triangles().data(), uint32_t(bvh.Nodes().size())};
	v.triangles = triangles.data();
	v.materials = materials.data();
	v.lights = scene ? scene->lights.data() : nullptr;
	v.lightCount = scene ? uint32_t(scene->lights.size()) : 0;
	v.textures = textures.data();
	v.srgbToLinear = srgbToLinear.data();
	v.background = background;
	v.epsilon = epsilon;
	v.hasTranslucent = hasTranslucent;
	if (scene && scene->environment.IsValid())
	{
		v.environment = scene->environment.texels.data();
		v.environmentSize = scene->environment.size;
		if (!environmentCdf.empty())
		{
			v.environmentCdf = environmentCdf.data();
			v.environmentRes = std::min(scene->environment.size, kEnvironmentMaxRes);
		}
	}
	v.exposure = scene ? scene->exposure : 1.0f;
	return v;
}

} // namespace cr
