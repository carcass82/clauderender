#include "cr/PtScene.h"
#include "cr/Types.h"

#include "cr/Log.h"

#include <glm/mat3x3.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cr
{

void PtScene::Build(const Scene& inS)
{
	Source = &inS;
	HasTranslucent = false;
	Triangles.clear();
	Materials.clear();
	Textures.clear();
	EnvironmentCdf = BuildEnvironmentCdf(inS.Environment);
	std::vector<glm::vec3> positions;

	for (const Material& m : inS.Materials)
	{
		PtMaterial pm;
		pm.Diffuse = m.Diffuse;
		pm.Specular = m.Specular;
		pm.Emissive = m.Emissive;
		pm.Shininess = std::max(m.Shininess, 1.0f);
		pm.DiffuseTexture = m.DiffuseTexture;
		pm.Opacity = m.Opacity;
		pm.Blend = m.Blend;
		pm.Transmission = m.Transmission;
		pm.Ior = m.Ior;
		pm.Tint = m.Diffuse;
		HasTranslucent = HasTranslucent || m.Blend;
		// Energy conservation: diffuse + specular reflectance must not exceed 1.
		float total = PtMaxComponent(pm.Diffuse + pm.Specular);
		if (total > 1.0f)
		{
			pm.Diffuse /= total;
			pm.Specular /= total;
		}
		float wd = PtLuminance(pm.Diffuse), ws = PtLuminance(pm.Specular);
		pm.DiffuseProbability = wd + ws > 0.0f ? wd / (wd + ws) : 1.0f;
		Materials.push_back(pm);
	}
	if (Materials.empty())
	{
		Materials.push_back({});
	}

	// Flatten every instance into world-space triangles.
	for (const MeshInstance& inst : inS.Instances)
	{
		const MeshData& mesh = inS.Meshes[inst.MeshIndex];
		glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(inst.Transform)));
		for (const SubMesh& sub : mesh.SubMeshes)
		{
			int material = std::clamp(sub.MaterialIndex, 0, int(Materials.size()) - 1);
			for (u32 i = sub.FirstIndex; i + 2 < sub.FirstIndex + sub.IndexCount; i += 3)
			{
				const Vertex* v[3] = {&mesh.Vertices[mesh.Indices[i]],
				                      &mesh.Vertices[mesh.Indices[i + 1]],
				                      &mesh.Vertices[mesh.Indices[i + 2]]};
				glm::vec3 p[3];
				for (int k = 0; k < 3; ++k)
				{
					p[k] = glm::vec3(inst.Transform * glm::vec4(v[k]->Position, 1.0f));
				}
				glm::vec3 cross = glm::cross(p[1] - p[0], p[2] - p[0]);
				if (glm::dot(cross, cross) <= 0.0f)
				{
					continue; // degenerate: cannot be hit
				}

				PtTriangle t;
				t.N0 = glm::normalize(normalMatrix * v[0]->Normal);
				t.N1 = glm::normalize(normalMatrix * v[1]->Normal);
				t.N2 = glm::normalize(normalMatrix * v[2]->Normal);
				t.Uv0 = v[0]->Uv;
				t.Uv1 = v[1]->Uv;
				t.Uv2 = v[2]->Uv;
				t.GeometricNormal = glm::normalize(cross);
				t.Material = material;
				Triangles.push_back(t);
				positions.insert(positions.end(), {p[0], p[1], p[2]});
			}
		}
	}

	auto start = std::chrono::steady_clock::now();
	Bvh.Build(positions);
	double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	LogInfo("Path tracing: BVH over {} triangles, {} nodes, built in {:.1f} ms",
	        Bvh.TriangleCount(),
	        Bvh.NodeCount(),
	        ms);

	for (const Image& image : inS.Images)
	{
		Textures.push_back({image.Width, image.Height, image.Pixels.data()});
	}
	SrgbToLinear.resize(256);
	for (int i = 0; i < 256; ++i)
	{
		float c = i / 255.0f;
		SrgbToLinear[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
	}

	Bounds bounds = inS.ComputeBounds();
	Background = inS.Background.value_or(glm::vec3(0.0f));
	Epsilon = bounds.IsValid() ? 1e-4f * std::max(1.0f, glm::length(bounds.Extent())) : 1e-4f;
}

PtSceneView PtScene::HostView() const
{
	PtSceneView v;
	v.Bvh = {Bvh.Nodes().data(), Bvh.Triangles().data(), u32(Bvh.Nodes().size())};
	v.Triangles = Triangles.data();
	v.Materials = Materials.data();
	v.Lights = Source ? Source->Lights.data() : nullptr;
	v.LightCount = Source ? u32(Source->Lights.size()) : 0;
	v.Textures = Textures.data();
	v.SrgbToLinear = SrgbToLinear.data();
	v.Background = Background;
	v.Epsilon = Epsilon;
	v.HasTranslucent = HasTranslucent;
	if (Source && Source->Environment.IsValid())
	{
		v.Environment = Source->Environment.Texels.data();
		v.EnvironmentSize = Source->Environment.Size;
		if (!EnvironmentCdf.empty())
		{
			v.EnvironmentCdf = EnvironmentCdf.data();
			v.EnvironmentRes = std::min(Source->Environment.Size, kENVIRONMENT_MAX_RES);
		}
	}
	v.Exposure = Source ? Source->Exposure : 1.0f;
	return v;
}

} // namespace cr
