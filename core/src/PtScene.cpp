#include "cr/PtScene.h"

#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Time.h"

#include "cr/Log.h"

namespace cr
{

void PtScene::Build(const Scene& inS)
{
	Source = &inS;
	HasTranslucent = false;
	Triangles.clear();
	Materials.clear();
	Textures.clear();
	EnvironmentCdf = BuildEnvironmentCdf(inS.Sky);
	cr::Array<cr::Float3> positions;

	for (const Material& m : inS.Materials)
	{
		PtMaterial pm;
		pm.Diffuse = m.Diffuse;
		pm.Specular = m.Specular;
		pm.Emissive = m.Emissive;
		pm.Shininess = cr::Max(m.Shininess, 1.0f);
		pm.DiffuseTexture = m.DiffuseTexture;
		pm.Opacity = m.Opacity;
		pm.Blend = m.Blend;
		pm.Transmission = m.Transmission;
		pm.Ior = m.Ior;
		pm.Tint = m.Diffuse;
		pm.NormalTexture = m.NormalTexture;
		pm.SpecularTexture = m.SpecularTexture;
		HasTranslucent = HasTranslucent || m.Blend;
		// Energy conservation: diffuse + specular reflectance must not exceed 1.
		f32 total = PtMaxComponent(pm.Diffuse + pm.Specular);
		if (total > 1.0f)
		{
			pm.Diffuse /= total;
			pm.Specular /= total;
		}
		f32 wd = PtLuminance(pm.Diffuse), ws = PtLuminance(pm.Specular);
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
		cr::Float3x3 normalMatrix = cr::Transpose(cr::Inverse(cr::Float3x3(inst.Transform)));
		for (const SubMesh& sub : mesh.SubMeshes)
		{
			i32 material = cr::Clamp(sub.MaterialIndex, 0, i32(Materials.size()) - 1);
			for (u32 i = sub.FirstIndex; i + 2 < sub.FirstIndex + sub.IndexCount; i += 3)
			{
				const Vertex* v[3] = {&mesh.Vertices[mesh.Indices[i]], &mesh.Vertices[mesh.Indices[i + 1]], &mesh.Vertices[mesh.Indices[i + 2]]};
				cr::Float3 p[3];
				for (i32 k = 0; k < 3; ++k)
				{
					p[k] = cr::Float3(inst.Transform * cr::Float4(v[k]->Position, 1.0f));
				}
				cr::Float3 cross = cr::Cross(p[1] - p[0], p[2] - p[0]);
				if (cr::Dot(cross, cross) <= 0.0f)
				{
					continue; // degenerate: cannot be hit
				}

				PtTriangle t;
				t.N0 = cr::Normalize(normalMatrix * v[0]->Normal);
				t.N1 = cr::Normalize(normalMatrix * v[1]->Normal);
				t.N2 = cr::Normalize(normalMatrix * v[2]->Normal);
				// Tangents are transformed like forward.vert does it.
				auto tangent = [&](i32 inK) { return cr::Float4(cr::Float3x3(inst.Transform) * cr::Float3(v[inK]->Tangent), v[inK]->Tangent.w); };
				t.T0 = tangent(0);
				t.T1 = tangent(1);
				t.T2 = tangent(2);
				t.Uv0 = v[0]->Uv;
				t.Uv1 = v[1]->Uv;
				t.Uv2 = v[2]->Uv;
				t.GeometricNormal = cr::Normalize(cross);
				t.Material = material;
				Triangles.push_back(t);
				positions.insert(positions.end(), {p[0], p[1], p[2]});
			}
		}
	}

	auto start = cr::Now();
	Bvh.Build(positions);
	f64 ms = cr::ElapsedMs(start);
	LogInfo("Path tracing: BVH over {} triangles, {} nodes, built in {:.1f} ms", Bvh.TriangleCount(), Bvh.NodeCount(), ms);

	for (const Image& image : inS.Images)
	{
		Textures.push_back({image.Width, image.Height, image.Pixels.data()});
	}
	SrgbToLinear.resize(256);
	for (i32 i = 0; i < 256; ++i)
	{
		f32 c = i / 255.0f;
		SrgbToLinear[i] = c <= 0.04045f ? c / 12.92f : cr::Pow((c + 0.055f) / 1.055f, 2.4f);
	}

	Bounds bounds = inS.ComputeBounds();
	Background = inS.Background.value_or(cr::Float3(0.0f));
	Epsilon = bounds.IsValid() ? 1e-4f * cr::Max(1.0f, cr::Length(bounds.Extent())) : 1e-4f;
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
	if (Source && Source->Sky.IsValid())
	{
		v.Environment = Source->Sky.Texels.data();
		v.EnvironmentSize = Source->Sky.Size;
		if (!EnvironmentCdf.empty())
		{
			v.EnvironmentCdf = EnvironmentCdf.data();
			v.EnvironmentRes = cr::Min(Source->Sky.Size, kENVIRONMENT_MAX_RES);
		}
	}
	v.Exposure = Source ? Source->Exposure : 1.0f;
	v.InvGamma = 1.0f / (Source ? Source->Gamma : 2.2f);
	return v;
}

} // namespace cr
