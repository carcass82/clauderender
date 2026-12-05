#include "cr/Primitives.h"
#include "cr/Log.h"

#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

#include <cmath>

namespace cr
{

namespace
{

void Finish(MeshData& mesh, const char* name)
{
	mesh.name = name;
	mesh.subMeshes = {{0, uint32_t(mesh.indices.size()), 0}};
	mesh.ComputeTangents();
	mesh.ComputeBounds();
}

} // namespace

MeshData MakeCube(float size)
{
	MeshData mesh;
	float h = size * 0.5f;
	// One face per axis direction, 4 vertices each so normals stay flat.
	const glm::vec3 normals[6]
	    = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
	for (const glm::vec3& n : normals)
	{
		glm::vec3 up = std::abs(n.y) > 0.5f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
		glm::vec3 right = glm::cross(up, n);
		auto base = uint32_t(mesh.vertices.size());
		const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
		for (const glm::vec2& c : corners)
		{
			Vertex v;
			v.position = (n + right * c.x + up * c.y) * h;
			v.normal = n;
			v.uv = c * 0.5f + 0.5f;
			mesh.vertices.push_back(v);
		}
		mesh.indices.insert(mesh.indices.end(),
		                    {base, base + 1, base + 2, base, base + 2, base + 3});
	}
	Finish(mesh, "cube");
	return mesh;
}

MeshData MakePlane(float size, float uvScale)
{
	MeshData mesh;
	float h = size * 0.5f;
	const glm::vec2 corners[4] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
	for (const glm::vec2& c : corners)
	{
		Vertex v;
		v.position = glm::vec3(c.x * h, 0.0f, c.y * h);
		v.normal = glm::vec3(0, 1, 0);
		v.uv = (c * 0.5f + 0.5f) * uvScale;
		mesh.vertices.push_back(v);
	}
	mesh.indices = {0, 1, 2, 0, 2, 3};
	Finish(mesh, "plane");
	return mesh;
}

MeshData MakeQuad(float width, float height)
{
	MeshData mesh;
	const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
	for (const glm::vec2& c : corners)
	{
		Vertex v;
		v.position = glm::vec3(c.x * width * 0.5f, c.y * height * 0.5f, 0.0f);
		v.normal = glm::vec3(0, 0, 1);
		v.uv = glm::vec2(c.x * 0.5f + 0.5f, 0.5f - c.y * 0.5f);
		mesh.vertices.push_back(v);
	}
	mesh.indices = {0, 1, 2, 0, 2, 3};
	Finish(mesh, "quad");
	return mesh;
}

MeshData MakeSphere(float radius, int segments, int rings)
{
	MeshData mesh;
	for (int r = 0; r <= rings; ++r)
	{
		float v = float(r) / rings;
		float phi = v * glm::pi<float>();
		for (int s = 0; s <= segments; ++s)
		{
			float u = float(s) / segments;
			float theta = u * glm::two_pi<float>();
			glm::vec3 n(std::sin(phi) * std::cos(theta),
			            std::cos(phi),
			            -std::sin(phi) * std::sin(theta));
			Vertex vert;
			vert.position = n * radius;
			vert.normal = n;
			vert.uv = glm::vec2(u, v);
			mesh.vertices.push_back(vert);
		}
	}
	for (int r = 0; r < rings; ++r)
	{
		for (int s = 0; s < segments; ++s)
		{
			uint32_t a = r * (segments + 1) + s;
			uint32_t b = a + segments + 1;
			mesh.indices.insert(mesh.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
		}
	}
	Finish(mesh, "sphere");
	return mesh;
}

Scene MakeDemoScene()
{
	Scene scene;
	// Sky radiance; tone mapped it matches ForwardRenderer's default clear color.
	scene.background = {0.21f, 0.37f, 0.84f};
	scene.camera = SceneCamera{.position = {0.0f, 3.0f, 9.0f},
	                           .target = {0.0f, 0.5f, 0.0f},
	                           .fovY = 60.0f};
	scene.meshes = {MakePlane(30.0f, 15.0f), MakeCube(1.0f), MakeSphere(0.6f)};

	// A procedural checker texture for the ground.
	Image checker;
	checker.width = checker.height = 64;
	checker.pixels.resize(64 * 64 * 4);
	for (int y = 0; y < 64; ++y)
	{
		for (int x = 0; x < 64; ++x)
		{
			uint8_t c = ((x / 32) ^ (y / 32)) ? 200 : 140;
			uint8_t* p = &checker.pixels[(y * 64 + x) * 4];
			p[0] = p[1] = p[2] = c;
			p[3] = 255;
		}
	}
	scene.images.push_back(std::move(checker));

	Material ground{.name = "ground",
	                .diffuse = glm::vec3(1.0f),
	                .specular = glm::vec3(0.1f),
	                .shininess = 16.0f,
	                .diffuseTexture = 0};
	Material red{.name = "red",
	             .diffuse = {0.8f, 0.15f, 0.1f},
	             .specular = glm::vec3(0.5f),
	             .shininess = 64.0f};
	Material blue{.name = "blue",
	              .diffuse = {0.1f, 0.3f, 0.85f},
	              .specular = glm::vec3(0.6f),
	              .shininess = 128.0f};
	// UV-checker on the spheres: tests texture import (file -> GPU / path tracer) and sphere UVs.
	Image uvChecker = Image::Load(std::string(CR_ASSET_DIR) + "/textures/uv_checker.png");
	if (uvChecker.IsValid())
	{
		blue = {.name = "uv_checker",
		        .diffuse = glm::vec3(1.0f),
		        .specular = glm::vec3(0.15f),
		        .shininess = 64.0f,
		        .diffuseTexture = int(scene.images.size())};
		scene.images.push_back(std::move(uvChecker));
	}
	else
	{
		LogWarning("Demo scene: uv_checker.png not found, spheres stay untextured");
	}
	Material white{.name = "white",
	               .diffuse = glm::vec3(0.85f),
	               .specular = glm::vec3(0.3f),
	               .shininess = 32.0f};
	scene.materials = {ground, red, blue, white};
	scene.meshes[0].subMeshes[0].materialIndex = 0;
	scene.meshes[1].subMeshes[0].materialIndex = 1;
	scene.meshes[2].subMeshes[0].materialIndex = 2;

	scene.instances.push_back({0, glm::mat4(1.0f)});
	for (int i = 0; i < 5; ++i)
	{
		float x = -4.0f + 2.0f * i;
		glm::mat4 box = glm::translate(glm::mat4(1.0f), glm::vec3(x, 0.5f + 0.25f * i, -1.5f));
		box = glm::rotate(box, 0.3f * i, glm::vec3(0, 1, 0));
		box = glm::scale(box, glm::vec3(1.0f, 1.0f + 0.5f * i, 1.0f));
		scene.instances.push_back({1, box});
		scene.instances.push_back({2, glm::translate(glm::mat4(1.0f), glm::vec3(x, 0.6f, 1.0f))});
	}
	// A tall pillar using a second material: duplicate the cube mesh with another material.
	MeshData pillar = MakeCube(1.0f);
	pillar.subMeshes[0].materialIndex = 3;
	scene.meshes.push_back(std::move(pillar));
	scene.instances.push_back({3,
	                           glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(0, 2.0f, -5.0f)),
	                                      glm::vec3(0.8f, 4.0f, 0.8f))});

	scene.lights.push_back({.type = LightType::Directional,
	                        .color = {1.0f, 0.95f, 0.85f},
	                        .intensity = 2.0f,
	                        .direction = {-0.5f, -1.0f, -0.35f}});
	scene.lights.push_back({.type = LightType::Point,
	                        .color = {1.0f, 0.5f, 0.2f},
	                        .intensity = 3.0f,
	                        .position = {-3.0f, 1.5f, 2.5f},
	                        .range = 6.0f,
	                        .castShadows = false});
	scene.lights.push_back({.type = LightType::Point,
	                        .color = {0.2f, 0.6f, 1.0f},
	                        .intensity = 3.0f,
	                        .position = {3.0f, 1.5f, 2.5f},
	                        .range = 6.0f,
	                        .castShadows = false});
	return scene;
}

} // namespace cr
