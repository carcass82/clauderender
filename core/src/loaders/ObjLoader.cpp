#include "cr/Log.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

namespace cr
{

bool LoadObj(const cr::String& inPath, Scene& outScene)
{
	tinyobj::ObjReaderConfig config;
	config.triangulate = true;
	config.mtl_search_path = cr::Path(inPath).parent_path().string();
	tinyobj::ObjReader reader;
	if (!reader.ParseFromFile(inPath, config))
	{
		LogError("OBJ '{}': {}", inPath, reader.Error());
		return false;
	}
	if (!reader.Warning().empty())
	{
		LogWarning("OBJ '{}': {}", inPath, reader.Warning());
	}

	const auto& attrib = reader.GetAttrib();
	const auto& objMaterials = reader.GetMaterials();
	const i32 materialBase = i32(outScene.Materials.size());
	const cr::Path dir = cr::Path(inPath).parent_path();

	// Textures are shared between materials: load each file once.
	cr::Map<cr::String, i32> textureIndex;
	auto loadTexture = [&](const cr::String& inName) -> i32
	{
		if (inName.empty())
		{
			return -1;
		}
		if (auto it = textureIndex.find(inName); it != textureIndex.end())
		{
			return it->second;
		}
		Image image = Image::Load((dir / inName).string());
		i32 index = image.IsValid() ? i32(outScene.Images.size()) : -1;
		if (image.IsValid())
		{
			outScene.Images.push_back(cr::Move(image));
		}
		textureIndex[inName] = index;
		return index;
	};

	// The metallic and roughness maps of an MTL file are two images; the material wants one.
	auto metallicRoughnessTexture = [&](const cr::String& inRoughness, const cr::String& inMetallic) -> i32
	{
		const i32 roughness = loadTexture(inRoughness);
		const i32 metallic = loadTexture(inMetallic);
		if (roughness < 0 && metallic < 0)
		{
			return -1;
		}
		const Image& first = outScene.Images[roughness >= 0 ? roughness : metallic];
		if (roughness >= 0 && metallic >= 0 && (outScene.Images[metallic].Width != first.Width || outScene.Images[metallic].Height != first.Height))
		{
			LogWarning("OBJ '{}': map_Pr and map_Pm differ in size, both are ignored", inPath);
			return -1;
		}
		Image merged = Image::Solid(255, 255, 255);
		merged.Width = first.Width;
		merged.Height = first.Height;
		merged.Path = first.Path;
		merged.Pixels.assign(usize(first.Width) * first.Height * 4, 255);
		for (usize p = 0; p < usize(first.Width) * first.Height; ++p)
		{
			if (roughness >= 0)
			{
				merged.Pixels[p * 4 + 1] = outScene.Images[roughness].Pixels[p * 4];
			}
			if (metallic >= 0)
			{
				merged.Pixels[p * 4 + 2] = outScene.Images[metallic].Pixels[p * 4];
			}
		}
		outScene.Images.push_back(cr::Move(merged));
		return i32(outScene.Images.size()) - 1;
	};

	bool specularDropped = false;
	for (const auto& m : objMaterials)
	{
		Material mat;
		mat.Name = m.name;
		mat.BaseColor = cr::Float3(m.diffuse[0], m.diffuse[1], m.diffuse[2]);
		mat.Emissive = cr::Float3(m.emission[0], m.emission[1], m.emission[2]);
		// Pm and Pr are the PBR extension of MTL (0 when absent). Without Pr, the Phong exponent Ns
		// gives the roughness: alpha^2 = 2 / (Ns + 2), alpha = roughness^2.
		mat.Metallic = cr::Clamp(m.metallic, 0.0f, 1.0f);
		mat.Roughness = m.roughness > 0.0f ? cr::Min(m.roughness, 1.0f) : cr::Pow(2.0f / (cr::Max(m.shininess, 0.0f) + 2.0f), 0.25f);
		specularDropped = specularDropped || !m.specular_texname.empty() || m.specular[0] > 0.0f || m.specular[1] > 0.0f || m.specular[2] > 0.0f;
		mat.Opacity = m.dissolve;
		mat.Blend = mat.Opacity < 1.0f;
		if (m.ior >= 1.0f)
		{
			mat.Ior = m.ior;
		}
		mat.BaseColorTexture = loadTexture(m.diffuse_texname);
		mat.NormalTexture = loadTexture(!m.normal_texname.empty() ? m.normal_texname : m.bump_texname);
		mat.MetallicRoughnessTexture = metallicRoughnessTexture(m.roughness_texname, m.metallic_texname);
		mat.EmissiveTexture = loadTexture(m.emissive_texname);
		if (mat.BaseColorTexture >= 0)
		{
			mat.BaseColor = cr::Float3(1.0f);
		}
		if (!m.roughness_texname.empty() && mat.MetallicRoughnessTexture >= 0)
		{
			mat.Roughness = 1.0f;
		}
		if (!m.metallic_texname.empty() && mat.MetallicRoughnessTexture >= 0)
		{
			mat.Metallic = 1.0f;
		}
		if (mat.EmissiveTexture >= 0)
		{
			mat.Emissive = cr::Float3(1.0f);
		}
		outScene.Materials.push_back(mat);
	}
	if (specularDropped)
	{
		LogWarning("OBJ '{}': Ks and map_Ks are ignored (materials are metallic-roughness)", inPath);
	}
	if (objMaterials.empty())
	{
		outScene.Materials.push_back(Material{.Name = "default"});
	}

	// One mesh per OBJ shape, one submesh per material used by the shape.
	for (const auto& shape : reader.GetShapes())
	{
		MeshData mesh;
		mesh.Name = shape.name;
		bool hasNormals = true;
		cr::Map<i32, cr::Array<u32>> indicesByMaterial;
		cr::Map<cr::Tuple<i32, i32, i32>, u32> vertexCache;

		for (usize f = 0; f < shape.mesh.indices.size() / 3; ++f)
		{
			i32 matId = shape.mesh.material_ids.empty() ? -1 : shape.mesh.material_ids[f];
			i32 material = materialBase + (matId < 0 || objMaterials.empty() ? 0 : matId);
			for (i32 k = 0; k < 3; ++k)
			{
				const tinyobj::index_t idx = shape.mesh.indices[f * 3 + k];
				auto key = cr::MakeTuple(idx.vertex_index, idx.normal_index, idx.texcoord_index);
				auto [it, inserted] = vertexCache.try_emplace(key, u32(mesh.Vertices.size()));
				if (inserted)
				{
					Vertex v;
					v.Position = cr::Float3(attrib.vertices[3 * idx.vertex_index],
					                        attrib.vertices[3 * idx.vertex_index + 1],
					                        attrib.vertices[3 * idx.vertex_index + 2]);
					if (idx.normal_index >= 0)
					{
						v.Normal = cr::Float3(attrib.normals[3 * idx.normal_index],
						                      attrib.normals[3 * idx.normal_index + 1],
						                      attrib.normals[3 * idx.normal_index + 2]);
					}
					else
					{
						hasNormals = false;
					}
					if (idx.texcoord_index >= 0)
					{
						v.Uv = cr::Float2(attrib.texcoords[2 * idx.texcoord_index], 1.0f - attrib.texcoords[2 * idx.texcoord_index + 1]);
					}
					mesh.Vertices.push_back(v);
				}
				indicesByMaterial[material].push_back(it->second);
			}
		}
		for (auto& [material, indices] : indicesByMaterial)
		{
			mesh.SubMeshes.push_back({u32(mesh.Indices.size()), u32(indices.size()), material});
			mesh.Indices.insert(mesh.Indices.end(), indices.begin(), indices.end());
		}
		if (!hasNormals)
		{
			mesh.ComputeNormals();
		}
		mesh.ComputeTangents();
		mesh.ComputeBounds();
		outScene.Instances.push_back({i32(outScene.Meshes.size()), cr::Float4x4(1.0f)});
		outScene.Meshes.push_back(cr::Move(mesh));
	}
	return true;
}

} // namespace cr
