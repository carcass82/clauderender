#include "cr/Log.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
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

	for (const auto& m : objMaterials)
	{
		Material mat;
		mat.Name = m.name;
		mat.Diffuse = cr::Float3(m.diffuse[0], m.diffuse[1], m.diffuse[2]);
		mat.Specular = cr::Float3(m.specular[0], m.specular[1], m.specular[2]);
		mat.Emissive = cr::Float3(m.emission[0], m.emission[1], m.emission[2]);
		mat.Shininess = m.shininess > 0.0f ? m.shininess : 32.0f;
		mat.Opacity = m.dissolve;
		mat.Blend = mat.Opacity < 1.0f;
		if (m.ior >= 1.0f)
		{
			mat.Ior = m.ior;
		}
		mat.DiffuseTexture = loadTexture(m.diffuse_texname);
		mat.NormalTexture = loadTexture(!m.normal_texname.empty() ? m.normal_texname : m.bump_texname);
		mat.SpecularTexture = loadTexture(m.specular_texname);
		if (mat.DiffuseTexture >= 0)
		{
			mat.Diffuse = cr::Float3(1.0f);
		}
		outScene.Materials.push_back(mat);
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
