#include "cr/Primitives.h"

#include "cr/Log.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

namespace
{

void Finish(MeshData& inoutMesh, const char* inName)
{
	inoutMesh.Name = inName;
	inoutMesh.SubMeshes = {{0, u32(inoutMesh.Indices.size()), 0}};
	inoutMesh.ComputeTangents();
	inoutMesh.ComputeBounds();
}

} // namespace

MeshData MakeCube(float inSize)
{
	MeshData mesh;
	float h = inSize * 0.5f;
	// One face per axis direction, 4 vertices each so normals stay flat.
	const cr::Float3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
	for (const cr::Float3& n : normals)
	{
		cr::Float3 up = cr::Abs(n.y) > 0.5f ? cr::Float3(0, 0, 1) : cr::Float3(0, 1, 0);
		cr::Float3 right = cr::Cross(up, n);
		auto base = u32(mesh.Vertices.size());
		const cr::Float2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
		for (const cr::Float2& c : corners)
		{
			Vertex v;
			v.Position = (n + right * c.x + up * c.y) * h;
			v.Normal = n;
			v.Uv = c * 0.5f + 0.5f;
			mesh.Vertices.push_back(v);
		}
		mesh.Indices.insert(mesh.Indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
	}
	Finish(mesh, "cube");
	return mesh;
}

MeshData MakePlane(float inSize, float inUvScale)
{
	MeshData mesh;
	float h = inSize * 0.5f;
	const cr::Float2 corners[4] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
	for (const cr::Float2& c : corners)
	{
		Vertex v;
		v.Position = cr::Float3(c.x * h, 0.0f, c.y * h);
		v.Normal = cr::Float3(0, 1, 0);
		v.Uv = (c * 0.5f + 0.5f) * inUvScale;
		mesh.Vertices.push_back(v);
	}
	mesh.Indices = {0, 1, 2, 0, 2, 3};
	Finish(mesh, "plane");
	return mesh;
}

MeshData MakeQuad(float inWidth, float inHeight)
{
	MeshData mesh;
	const cr::Float2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
	for (const cr::Float2& c : corners)
	{
		Vertex v;
		v.Position = cr::Float3(c.x * inWidth * 0.5f, c.y * inHeight * 0.5f, 0.0f);
		v.Normal = cr::Float3(0, 0, 1);
		v.Uv = cr::Float2(c.x * 0.5f + 0.5f, 0.5f - c.y * 0.5f);
		mesh.Vertices.push_back(v);
	}
	mesh.Indices = {0, 1, 2, 0, 2, 3};
	Finish(mesh, "quad");
	return mesh;
}

MeshData MakeSphere(float inRadius, int inSegments, int inRings)
{
	MeshData mesh;
	for (int r = 0; r <= inRings; ++r)
	{
		float v = float(r) / inRings;
		float phi = v * cr::kPI;
		for (int s = 0; s <= inSegments; ++s)
		{
			float u = float(s) / inSegments;
			float theta = u * cr::kTWO_PI;
			cr::Float3 n(cr::Sin(phi) * cr::Cos(theta), cr::Cos(phi), -cr::Sin(phi) * cr::Sin(theta));
			Vertex vert;
			vert.Position = n * inRadius;
			vert.Normal = n;
			vert.Uv = cr::Float2(u, v);
			mesh.Vertices.push_back(vert);
		}
	}
	for (int r = 0; r < inRings; ++r)
	{
		for (int s = 0; s < inSegments; ++s)
		{
			u32 a = r * (inSegments + 1) + s;
			u32 b = a + inSegments + 1;
			mesh.Indices.insert(mesh.Indices.end(), {a, b, a + 1, a + 1, b, b + 1});
		}
	}
	Finish(mesh, "sphere");
	return mesh;
}

Scene MakeDemoScene()
{
	Scene scene;
	// Sky radiance; tone mapped it matches ForwardRenderer's default clear color.
	scene.Background = {0.21f, 0.37f, 0.84f};
	scene.Camera = SceneCamera{.Position = {0.0f, 3.0f, 9.0f}, .Target = {0.0f, 0.5f, 0.0f}, .FovY = 60.0f};
	scene.Meshes = {MakePlane(30.0f, 15.0f), MakeCube(1.0f), MakeSphere(0.6f)};

	// A procedural checker texture for the ground.
	Image checker;
	checker.Width = checker.Height = 64;
	checker.Pixels.resize(64 * 64 * 4);
	for (int y = 0; y < 64; ++y)
	{
		for (int x = 0; x < 64; ++x)
		{
			u8 c = ((x / 32) ^ (y / 32)) ? 200 : 140;
			u8* p = &checker.Pixels[(y * 64 + x) * 4];
			p[0] = p[1] = p[2] = c;
			p[3] = 255;
		}
	}
	scene.Images.push_back(cr::Move(checker));

	Material ground{.Name = "ground", .Diffuse = cr::Float3(1.0f), .Specular = cr::Float3(0.1f), .Shininess = 16.0f, .DiffuseTexture = 0};
	Material red{.Name = "red", .Diffuse = {0.8f, 0.15f, 0.1f}, .Specular = cr::Float3(0.5f), .Shininess = 64.0f};
	Material blue{.Name = "blue", .Diffuse = {0.1f, 0.3f, 0.85f}, .Specular = cr::Float3(0.6f), .Shininess = 128.0f};
	// UV-checker on the spheres: tests texture import (file -> GPU / path tracer) and sphere UVs.
	Image uvChecker = Image::Load(cr::String(CR_ASSET_DIR) + "/textures/uv_checker.png");
	if (uvChecker.IsValid())
	{
		blue = {.Name = "uv_checker",
		        .Diffuse = cr::Float3(1.0f),
		        .Specular = cr::Float3(0.15f),
		        .Shininess = 64.0f,
		        .DiffuseTexture = int(scene.Images.size())};
		scene.Images.push_back(cr::Move(uvChecker));
	}
	else
	{
		LogWarning("Demo scene: uv_checker.png not found, spheres stay untextured");
	}
	Material white{.Name = "white", .Diffuse = cr::Float3(0.85f), .Specular = cr::Float3(0.3f), .Shininess = 32.0f};
	scene.Materials = {ground, red, blue, white};
	scene.Meshes[0].SubMeshes[0].MaterialIndex = 0;
	scene.Meshes[1].SubMeshes[0].MaterialIndex = 1;
	scene.Meshes[2].SubMeshes[0].MaterialIndex = 2;

	scene.Instances.push_back({0, cr::Float4x4(1.0f)});
	for (int i = 0; i < 5; ++i)
	{
		float x = -4.0f + 2.0f * i;
		cr::Float4x4 box = cr::Translate(cr::Float4x4(1.0f), cr::Float3(x, 0.5f + 0.25f * i, -1.5f));
		box = cr::Rotate(box, 0.3f * i, cr::Float3(0, 1, 0));
		box = cr::Scale(box, cr::Float3(1.0f, 1.0f + 0.5f * i, 1.0f));
		scene.Instances.push_back({1, box});
		scene.Instances.push_back({2, cr::Translate(cr::Float4x4(1.0f), cr::Float3(x, 0.6f, 1.0f))});
	}
	// A tall pillar using a second material: duplicate the cube mesh with another material.
	MeshData pillar = MakeCube(1.0f);
	pillar.SubMeshes[0].MaterialIndex = 3;
	scene.Meshes.push_back(cr::Move(pillar));
	scene.Instances.push_back({3, cr::Scale(cr::Translate(cr::Float4x4(1.0f), cr::Float3(0, 2.0f, -5.0f)), cr::Float3(0.8f, 4.0f, 0.8f))});

	scene.Lights.push_back({.Type = LightType::eDIRECTIONAL, .Color = {1.0f, 0.95f, 0.85f}, .Intensity = 2.0f, .Direction = {-0.5f, -1.0f, -0.35f}});
	scene.Lights.push_back({.Type = LightType::ePOINT,
	                        .Color = {1.0f, 0.5f, 0.2f},
	                        .Intensity = 3.0f,
	                        .Position = {-3.0f, 1.5f, 2.5f},
	                        .Range = 6.0f,
	                        .CastShadows = false});
	scene.Lights.push_back({.Type = LightType::ePOINT,
	                        .Color = {0.2f, 0.6f, 1.0f},
	                        .Intensity = 3.0f,
	                        .Position = {3.0f, 1.5f, 2.5f},
	                        .Range = 6.0f,
	                        .CastShadows = false});
	return scene;
}

} // namespace cr
