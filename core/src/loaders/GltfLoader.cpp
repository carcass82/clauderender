// glTF 2.0 loader (.gltf / .glb) built on tinygltf v2 (external/tinygltf).

#include "cr/Log.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "loaders/CompressedImage.h"

// tinygltf uses the system nlohmann_json and stb, like the rest of core.
// stb's implementation lives in Image.cpp; here we only need its declarations.
#include <nlohmann/json.hpp>
#include <stb_image.h>
#include <stb_image_write.h>
#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_NO_INCLUDE_STB_IMAGE
#define TINYGLTF_NO_INCLUDE_STB_IMAGE_WRITE
#include <tiny_gltf.h>

#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>

namespace cr
{

namespace
{

struct GltfContext
{
	const tinygltf::Model& Model;
	Scene& Scene;
	int MaterialBase = 0;      // index of the first glTF material in Scene::materials
	std::map<int, int> Images; // glTF image -> Scene::images index (-1 if unusable)
	std::map<int, int> Meshes; // glTF mesh -> Scene::meshes index
};

glm::vec3 ToVec3(const std::vector<double>& inV, glm::vec3 inFallback)
{
	return inV.size() >= 3 ? glm::vec3(float(inV[0]), float(inV[1]), float(inV[2])) : inFallback;
}

// Converts a decoded glTF image (1-4 channels, 8 or 16 bits) to an RGBA8 cr::Image.
Image ConvertImage(const tinygltf::Image& inSrc)
{
	Image image;
	if (inSrc.width <= 0 || inSrc.height <= 0 || inSrc.image.empty() || inSrc.component < 1 || inSrc.component > 4
	    || (inSrc.bits != 8 && inSrc.bits != 16))
	{
		LogWarning("glTF: image '{}' has an unsupported layout, skipped", inSrc.name.empty() ? inSrc.uri : inSrc.name);
		return image;
	}
	image.Width = inSrc.width;
	image.Height = inSrc.height;
	image.Path = inSrc.uri;
	image.Pixels.resize(usize(inSrc.width) * inSrc.height * 4);
	const usize bytesPerChannel = inSrc.bits / 8;
	for (usize i = 0; i < usize(inSrc.width) * inSrc.height; ++i)
	{
		u8 c[4] = {0, 0, 0, 255};
		for (int k = 0; k < inSrc.component; ++k)
		{
			// 16-bit data is little endian: keep the most significant byte.
			c[k] = inSrc.image[(i * inSrc.component + k) * bytesPerChannel + (bytesPerChannel - 1)];
		}
		if (inSrc.component <= 2)
		{ // grey (+ alpha)
			c[3] = inSrc.component == 2 ? c[1] : 255;
			c[1] = c[2] = c[0];
		}
		std::memcpy(&image.Pixels[i * 4], c, 4);
	}
	return image;
}

// tinygltf decodes images itself (with stb): hand DDS and KTX ones to our decoder.
bool LoadImageData(tinygltf::Image* outImage,
                   const int inIndex,
                   std::string* outError,
                   std::string* outWarning,
                   int inWidth,
                   int inHeight,
                   const unsigned char* inBytes,
                   int inSize,
                   void* inUserData)
{
	if (inSize <= 0 || !IsDdsOrKtx(inBytes, usize(inSize)))
	{
		return tinygltf::LoadImageData(outImage,
		                               inIndex,
		                               outError,
		                               outWarning,
		                               inWidth,
		                               inHeight,
		                               inBytes,
		                               inSize,
		                               inUserData);
	}
	Image decoded;
	std::string reason;
	if (!DecodeDdsOrKtx(inBytes, usize(inSize), decoded, reason))
	{
		if (outError)
		{
			*outError += "image " + std::to_string(inIndex) + ": " + reason + "\n";
		}
		return false;
	}
	outImage->width = decoded.Width;
	outImage->height = decoded.Height;
	outImage->component = 4;
	outImage->bits = 8;
	outImage->pixel_type = TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE;
	outImage->image = std::move(decoded.Pixels);
	return true;
}

int LoadTexture(GltfContext& inoutCtx, int inTextureIndex)
{
	if (inTextureIndex < 0 || inTextureIndex >= int(inoutCtx.Model.textures.size()))
	{
		return -1;
	}
	int source = inoutCtx.Model.textures[inTextureIndex].source;
	if (source < 0 || source >= int(inoutCtx.Model.images.size()))
	{
		return -1;
	}
	if (auto it = inoutCtx.Images.find(source); it != inoutCtx.Images.end())
	{
		return it->second;
	}

	Image image = ConvertImage(inoutCtx.Model.images[source]);
	int index = image.IsValid() ? int(inoutCtx.Scene.Images.size()) : -1;
	if (image.IsValid())
	{
		inoutCtx.Scene.Images.push_back(std::move(image));
	}
	inoutCtx.Images[source] = index;
	return index;
}

// Maps the glTF metallic-roughness material to Blinn-Phong (approximate).
Material ConvertMaterial(GltfContext& inoutCtx, const tinygltf::Material& inM)
{
	const auto& pbr = inM.pbrMetallicRoughness;
	Material mat;
	mat.Name = inM.name;
	mat.Diffuse = ToVec3(pbr.baseColorFactor, glm::vec3(1.0f));
	mat.Opacity = pbr.baseColorFactor.size() >= 4 ? float(pbr.baseColorFactor[3]) : 1.0f;
	if (inM.alphaMode == "OPAQUE")
	{
		mat.Opacity = 1.0f; // alpha is ignored for opaque materials
	}
	mat.Blend = inM.alphaMode == "BLEND";
	if (auto it = inM.extensions.find("KHR_materials_transmission"); it != inM.extensions.end())
	{
		if (it->second.Has("transmissionFactor"))
		{
			mat.Transmission = std::clamp(float(it->second.Get("transmissionFactor").GetNumberAsDouble()), 0.0f, 1.0f);
		}
	}
	if (auto it = inM.extensions.find("KHR_materials_ior"); it != inM.extensions.end())
	{
		if (it->second.Has("ior"))
		{
			mat.Ior = std::max(float(it->second.Get("ior").GetNumberAsDouble()), 1.0f);
		}
	}
	float roughness = std::clamp(float(pbr.roughnessFactor), 0.0f, 1.0f);
	float r4 = roughness * roughness * roughness * roughness;
	mat.Shininess = std::clamp(2.0f / std::max(r4, 1e-4f) - 2.0f, 1.0f, 2048.0f);
	float metallic = std::clamp(float(pbr.metallicFactor), 0.0f, 1.0f);
	mat.Specular = glm::mix(glm::vec3(0.04f), mat.Diffuse, metallic);
	mat.Diffuse *= 1.0f - metallic;
	mat.DiffuseTexture = LoadTexture(inoutCtx, pbr.baseColorTexture.index);
	mat.NormalTexture = LoadTexture(inoutCtx, inM.normalTexture.index);
	mat.Emissive = ToVec3(inM.emissiveFactor, glm::vec3(0.0f));
	return mat;
}

// Reads an accessor as `components` floats per element (normalized integers are converted).
// shortcut: sparse accessors are not supported; add them if a model needs them.
bool ReadFloats(const tinygltf::Model& inModel, int inAccessorIndex, int inComponents, std::vector<float>& outValues)
{
	if (inAccessorIndex < 0 || inAccessorIndex >= int(inModel.accessors.size()))
	{
		return false;
	}
	const tinygltf::Accessor& acc = inModel.accessors[inAccessorIndex];
	if (acc.bufferView < 0 || acc.sparse.isSparse || tinygltf::GetNumComponentsInType(u32(acc.type)) != inComponents)
	{
		return false;
	}
	const tinygltf::BufferView& view = inModel.bufferViews[acc.bufferView];
	const tinygltf::Buffer& buffer = inModel.buffers[view.buffer];
	const int componentSize = tinygltf::GetComponentSizeInBytes(u32(acc.componentType));
	const int stride = acc.ByteStride(view);
	if (componentSize <= 0 || stride <= 0)
	{
		return false;
	}
	const usize start = view.byteOffset + acc.byteOffset;
	if (acc.count > 0
	    && start + (acc.count - 1) * usize(stride) + usize(inComponents) * componentSize > buffer.data.size())
	{
		return false;
	}

	outValues.resize(acc.count * inComponents);
	for (usize i = 0; i < acc.count; ++i)
	{
		const u8* element = buffer.data.data() + start + i * stride;
		for (int c = 0; c < inComponents; ++c)
		{
			const u8* p = element + c * componentSize;
			float v = 0.0f;
			switch (acc.componentType)
			{
			case TINYGLTF_COMPONENT_TYPE_FLOAT:
				std::memcpy(&v, p, 4);
				break;
			case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
				v = *p / 255.0f;
				break;
			case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
			{
				u16 s;
				std::memcpy(&s, p, 2);
				v = s / 65535.0f;
				break;
			}
			default:
				return false; // other types are not valid for the attributes we read
			}
			outValues[i * inComponents + c] = v;
		}
	}
	return true;
}

bool ReadIndices(const tinygltf::Model& inModel, int inAccessorIndex, std::vector<u32>& outIndices)
{
	if (inAccessorIndex < 0 || inAccessorIndex >= int(inModel.accessors.size()))
	{
		return false;
	}
	const tinygltf::Accessor& acc = inModel.accessors[inAccessorIndex];
	if (acc.bufferView < 0 || acc.sparse.isSparse || acc.type != TINYGLTF_TYPE_SCALAR)
	{
		return false;
	}
	const tinygltf::BufferView& view = inModel.bufferViews[acc.bufferView];
	const tinygltf::Buffer& buffer = inModel.buffers[view.buffer];
	const int size = tinygltf::GetComponentSizeInBytes(u32(acc.componentType));
	const int stride = acc.ByteStride(view);
	const usize start = view.byteOffset + acc.byteOffset;
	if (size <= 0 || stride <= 0
	    || (acc.count > 0 && start + (acc.count - 1) * usize(stride) + usize(size) > buffer.data.size()))
	{
		return false;
	}

	outIndices.resize(acc.count);
	for (usize i = 0; i < acc.count; ++i)
	{
		const u8* p = buffer.data.data() + start + i * stride;
		switch (acc.componentType)
		{
		case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
			outIndices[i] = *p;
			break;
		case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
		{
			u16 s;
			std::memcpy(&s, p, 2);
			outIndices[i] = s;
			break;
		}
		case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
			std::memcpy(&outIndices[i], p, 4);
			break;
		default:
			return false;
		}
	}
	return true;
}

int ConvertMesh(GltfContext& inoutCtx, int inMeshIndex)
{
	if (auto it = inoutCtx.Meshes.find(inMeshIndex); it != inoutCtx.Meshes.end())
	{
		return it->second;
	}
	const tinygltf::Mesh& gm = inoutCtx.Model.meshes[inMeshIndex];

	MeshData mesh;
	mesh.Name = gm.name;
	bool needNormals = false, needTangents = false;
	for (const tinygltf::Primitive& prim : gm.primitives)
	{
		if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1)
		{
			continue; // -1 = default (triangles)
		}
		auto attribute = [&](const char* inName)
		{
			auto it = prim.attributes.find(inName);
			return it != prim.attributes.end() ? it->second : -1;
		};

		std::vector<float> pos, nrm, uv, tan;
		if (!ReadFloats(inoutCtx.Model, attribute("POSITION"), 3, pos))
		{
			LogWarning("glTF: mesh '{}' has a primitive without readable positions, skipped", gm.name);
			continue;
		}
		const usize count = pos.size() / 3;
		bool hasNormals = ReadFloats(inoutCtx.Model, attribute("NORMAL"), 3, nrm) && nrm.size() == count * 3;
		bool hasUVs = ReadFloats(inoutCtx.Model, attribute("TEXCOORD_0"), 2, uv) && uv.size() == count * 2;
		bool hasTangents = ReadFloats(inoutCtx.Model, attribute("TANGENT"), 4, tan) && tan.size() == count * 4;

		auto base = u32(mesh.Vertices.size());
		for (usize v = 0; v < count; ++v)
		{
			Vertex vert;
			vert.Position = glm::make_vec3(&pos[v * 3]);
			if (hasNormals)
			{
				vert.Normal = glm::make_vec3(&nrm[v * 3]);
			}
			if (hasUVs)
			{
				vert.Uv = glm::make_vec2(&uv[v * 2]); // glTF UV origin is top-left, like cr::Image
			}
			if (hasTangents)
			{
				vert.Tangent = glm::make_vec4(&tan[v * 4]);
			}
			mesh.Vertices.push_back(vert);
		}
		needNormals |= !hasNormals;
		needTangents |= !hasTangents;

		std::vector<u32> indices;
		if (prim.indices >= 0)
		{
			if (!ReadIndices(inoutCtx.Model, prim.indices, indices))
			{
				LogWarning("glTF: mesh '{}' has unreadable indices, primitive skipped", gm.name);
				mesh.Vertices.resize(base);
				continue;
			}
		}
		else
		{
			indices.resize(count);
			for (usize i = 0; i < count; ++i)
			{
				indices[i] = u32(i);
			}
		}
		auto first = u32(mesh.Indices.size());
		for (u32 i : indices)
		{
			if (i >= count)
			{ // out of range: keep the mesh valid
				LogWarning("glTF: mesh '{}' has an index out of range", gm.name);
				i = 0;
			}
			mesh.Indices.push_back(base + i);
		}
		int material = prim.material >= 0 ? inoutCtx.MaterialBase + prim.material
		                                  : inoutCtx.MaterialBase + int(inoutCtx.Model.materials.size()); // default
		mesh.SubMeshes.push_back({first, u32(mesh.Indices.size()) - first, material});
	}
	if (needNormals)
	{
		mesh.ComputeNormals();
	}
	if (needTangents)
	{
		mesh.ComputeTangents();
	}
	mesh.ComputeBounds();

	int index = int(inoutCtx.Scene.Meshes.size());
	inoutCtx.Scene.Meshes.push_back(std::move(mesh));
	inoutCtx.Meshes[inMeshIndex] = index;
	return index;
}

glm::mat4 LocalTransform(const tinygltf::Node& inNode)
{
	if (inNode.matrix.size() == 16)
	{
		glm::mat4 m;
		for (int i = 0; i < 16; ++i)
		{
			glm::value_ptr(m)[i] = float(inNode.matrix[i]); // both column-major
		}
		return m;
	}
	glm::mat4 m(1.0f);
	if (inNode.translation.size() == 3)
	{
		m = glm::translate(m, ToVec3(inNode.translation, glm::vec3(0.0f)));
	}
	if (inNode.rotation.size() == 4)
	{
		glm::quat q(float(inNode.rotation[3]),
		            float(inNode.rotation[0]),
		            float(inNode.rotation[1]),
		            float(inNode.rotation[2])); // glTF stores x, y, z, w
		m *= glm::mat4_cast(q);
	}
	if (inNode.scale.size() == 3)
	{
		m = glm::scale(m, ToVec3(inNode.scale, glm::vec3(1.0f)));
	}
	return m;
}

void VisitNode(GltfContext& inoutCtx, int inNodeIndex, const glm::mat4& inParent, int inDepth)
{
	if (inNodeIndex < 0 || inNodeIndex >= int(inoutCtx.Model.nodes.size()) || inDepth > 64)
	{
		return; // guards bad files
	}
	const tinygltf::Node& node = inoutCtx.Model.nodes[inNodeIndex];
	glm::mat4 world = inParent * LocalTransform(node);

	if (node.mesh >= 0 && node.mesh < int(inoutCtx.Model.meshes.size()))
	{
		inoutCtx.Scene.Instances.push_back({ConvertMesh(inoutCtx, node.mesh), world});
	}

	// KHR_lights_punctual: directional and point lights (spot lights become point lights).
	if (node.light >= 0 && node.light < int(inoutCtx.Model.lights.size()))
	{
		const tinygltf::Light& gl = inoutCtx.Model.lights[node.light];
		Light light;
		light.Color = ToVec3(gl.color, glm::vec3(1.0f));
		light.Intensity = float(gl.intensity);
		light.Position = glm::vec3(world[3]);
		light.Direction = glm::normalize(-glm::vec3(world[2])); // glTF lights point down -Z
		light.Range = gl.range > 0.0 ? float(gl.range) : 10.0f;
		light.Type = gl.type == "directional" ? LightType::eDIRECTIONAL : LightType::ePOINT;
		inoutCtx.Scene.Lights.push_back(light);
	}

	for (int child : node.children)
	{
		VisitNode(inoutCtx, child, world, inDepth + 1);
	}
}

} // namespace

bool LoadGltf(const std::string& inPath, Scene& outScene)
{
	tinygltf::Model model;
	tinygltf::TinyGLTF loader;
	loader.SetImageLoader(LoadImageData, nullptr);
	std::string err, warn;
	bool binary = std::filesystem::path(inPath).extension() == ".glb";
	bool ok = binary ? loader.LoadBinaryFromFile(&model, &err, &warn, inPath)
	                 : loader.LoadASCIIFromFile(&model, &err, &warn, inPath);
	if (!warn.empty())
	{
		LogWarning("glTF '{}': {}", inPath, warn);
	}
	if (!ok)
	{
		LogError("glTF '{}': {}", inPath, err.empty() ? "load failed" : err);
		return false;
	}

	GltfContext ctx{model, outScene};
	ctx.MaterialBase = int(outScene.Materials.size());
	for (const tinygltf::Material& m : model.materials)
	{
		outScene.Materials.push_back(ConvertMaterial(ctx, m));
	}
	outScene.Materials.push_back(Material{.Name = "default"});

	int sceneIndex = model.defaultScene >= 0 ? model.defaultScene : (model.scenes.empty() ? -1 : 0);
	if (sceneIndex >= 0 && sceneIndex < int(model.scenes.size()))
	{
		for (int node : model.scenes[sceneIndex].nodes)
		{
			VisitNode(ctx, node, glm::mat4(1.0f), 0);
		}
	}
	else
	{
		// No scene: draw every root node (nodes that are nobody's child).
		std::vector<bool> isChild(model.nodes.size(), false);
		for (const tinygltf::Node& n : model.nodes)
		{
			for (int c : n.children)
			{
				if (c >= 0 && c < int(isChild.size()))
				{
					isChild[c] = true;
				}
			}
		}
		for (usize i = 0; i < model.nodes.size(); ++i)
		{
			if (!isChild[i])
			{
				VisitNode(ctx, int(i), glm::mat4(1.0f), 0);
			}
		}
	}
	return true;
}

} // namespace cr
