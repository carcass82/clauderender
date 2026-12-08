// glTF 2.0 loader (.gltf / .glb) built on tinygltf v2 (external/tinygltf).

#include "cr/Log.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Math.h"
#include "cr/base/MathTransform.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"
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

namespace cr
{

namespace
{

struct GltfContext
{
	const tinygltf::Model& Model;
	Scene& SceneRef;
	i32 MaterialBase = 0;     // index of the first glTF material in Scene::materials
	cr::Map<i32, i32> Images; // glTF image -> Scene::images index (-1 if unusable)
	cr::Map<i32, i32> Meshes; // glTF mesh -> Scene::meshes index
};

cr::Float3 ToVec3(const cr::Array<f64>& inV, cr::Float3 inFallback)
{
	return inV.size() >= 3 ? cr::Float3(f32(inV[0]), f32(inV[1]), f32(inV[2])) : inFallback;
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
		for (i32 k = 0; k < inSrc.component; ++k)
		{
			// 16-bit data is little endian: keep the most significant byte.
			c[k] = inSrc.image[(i * inSrc.component + k) * bytesPerChannel + (bytesPerChannel - 1)];
		}
		if (inSrc.component <= 2)
		{ // grey (+ alpha)
			c[3] = inSrc.component == 2 ? c[1] : 255;
			c[1] = c[2] = c[0];
		}
		cr::MemCopy(&image.Pixels[i * 4], c, 4);
	}
	return image;
}

// tinygltf decodes images itself (with stb): hand DDS and KTX ones to our decoder.
bool LoadImageData(tinygltf::Image* outImage,
                   const i32 inIndex,
                   cr::String* outError,
                   cr::String* outWarning,
                   i32 inWidth,
                   i32 inHeight,
                   const u8* inBytes,
                   i32 inSize,
                   void* inUserData)
{
	if (inSize <= 0 || !IsDdsOrKtx(inBytes, usize(inSize)))
	{
		return tinygltf::LoadImageData(outImage, inIndex, outError, outWarning, inWidth, inHeight, inBytes, inSize, inUserData);
	}
	Image decoded;
	cr::String reason;
	if (!DecodeDdsOrKtx(inBytes, usize(inSize), decoded, reason))
	{
		if (outError)
		{
			*outError += "image " + cr::ToString(inIndex) + ": " + reason + "\n";
		}
		return false;
	}
	outImage->width = decoded.Width;
	outImage->height = decoded.Height;
	outImage->component = 4;
	outImage->bits = 8;
	outImage->pixel_type = TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE;
	outImage->image = cr::Move(decoded.Pixels);
	return true;
}

i32 LoadTexture(GltfContext& inoutCtx, i32 inTextureIndex)
{
	if (inTextureIndex < 0 || inTextureIndex >= i32(inoutCtx.Model.textures.size()))
	{
		return -1;
	}
	i32 source = inoutCtx.Model.textures[inTextureIndex].source;
	if (source < 0 || source >= i32(inoutCtx.Model.images.size()))
	{
		return -1;
	}
	if (auto it = inoutCtx.Images.find(source); it != inoutCtx.Images.end())
	{
		return it->second;
	}

	Image image = ConvertImage(inoutCtx.Model.images[source]);
	i32 index = image.IsValid() ? i32(inoutCtx.SceneRef.Images.size()) : -1;
	if (image.IsValid())
	{
		inoutCtx.SceneRef.Images.push_back(cr::Move(image));
	}
	inoutCtx.Images[source] = index;
	return index;
}

// glTF's metallic-roughness material has the same parameters. Not read: texture transforms, the
// strength of occlusion textures and the scale of normal textures.
Material ConvertMaterial(GltfContext& inoutCtx, const tinygltf::Material& inM)
{
	const auto& pbr = inM.pbrMetallicRoughness;
	auto extensionNumber = [&](const char* inExtension, const char* inKey, f32 inFallback)
	{
		auto it = inM.extensions.find(inExtension);
		return it != inM.extensions.end() && it->second.Has(inKey) ? f32(it->second.Get(inKey).GetNumberAsDouble()) : inFallback;
	};
	Material mat;
	mat.Name = inM.name;
	mat.BaseColor = ToVec3(pbr.baseColorFactor, cr::Float3(1.0f));
	mat.Opacity = pbr.baseColorFactor.size() >= 4 ? f32(pbr.baseColorFactor[3]) : 1.0f;
	if (inM.alphaMode == "OPAQUE")
	{
		mat.Opacity = 1.0f; // alpha is ignored for opaque materials
	}
	mat.Blend = inM.alphaMode == "BLEND";
	mat.Metallic = cr::Clamp(f32(pbr.metallicFactor), 0.0f, 1.0f);
	mat.Roughness = cr::Clamp(f32(pbr.roughnessFactor), 0.0f, 1.0f);
	mat.Transmission = cr::Clamp(extensionNumber("KHR_materials_transmission", "transmissionFactor", 0.0f), 0.0f, 1.0f);
	mat.Ior = cr::Max(extensionNumber("KHR_materials_ior", "ior", mat.Ior), 1.0f);
	// F0 = ((ior - 1) / (ior + 1))^2 = 0.16 reflectance^2
	mat.Reflectance = cr::Min(2.5f * (mat.Ior - 1.0f) / (mat.Ior + 1.0f), 1.0f);
	mat.Emissive = ToVec3(inM.emissiveFactor, cr::Float3(0.0f)) * extensionNumber("KHR_materials_emissive_strength", "emissiveStrength", 1.0f);
	mat.BaseColorTexture = LoadTexture(inoutCtx, pbr.baseColorTexture.index);
	mat.MetallicRoughnessTexture = LoadTexture(inoutCtx, pbr.metallicRoughnessTexture.index);
	mat.OcclusionTexture = LoadTexture(inoutCtx, inM.occlusionTexture.index);
	mat.EmissiveTexture = LoadTexture(inoutCtx, inM.emissiveTexture.index);
	mat.NormalTexture = LoadTexture(inoutCtx, inM.normalTexture.index);
	return mat;
}

// Reads an accessor as `components` floats per element (normalized integers are converted).
// shortcut: sparse accessors are not supported; add them if a model needs them.
bool ReadFloats(const tinygltf::Model& inModel, i32 inAccessorIndex, i32 inComponents, cr::Array<f32>& outValues)
{
	if (inAccessorIndex < 0 || inAccessorIndex >= i32(inModel.accessors.size()))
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
	const i32 componentSize = tinygltf::GetComponentSizeInBytes(u32(acc.componentType));
	const i32 stride = acc.ByteStride(view);
	if (componentSize <= 0 || stride <= 0)
	{
		return false;
	}
	const usize start = view.byteOffset + acc.byteOffset;
	if (acc.count > 0 && start + (acc.count - 1) * usize(stride) + usize(inComponents) * componentSize > buffer.data.size())
	{
		return false;
	}

	outValues.resize(acc.count * inComponents);
	for (usize i = 0; i < acc.count; ++i)
	{
		const u8* element = buffer.data.data() + start + i * stride;
		for (i32 c = 0; c < inComponents; ++c)
		{
			const u8* p = element + c * componentSize;
			f32 v = 0.0f;
			switch (acc.componentType)
			{
			case TINYGLTF_COMPONENT_TYPE_FLOAT:
				cr::MemCopy(&v, p, 4);
				break;
			case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
				v = *p / 255.0f;
				break;
			case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
			{
				u16 s;
				cr::MemCopy(&s, p, 2);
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

bool ReadIndices(const tinygltf::Model& inModel, i32 inAccessorIndex, cr::Array<u32>& outIndices)
{
	if (inAccessorIndex < 0 || inAccessorIndex >= i32(inModel.accessors.size()))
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
	const i32 size = tinygltf::GetComponentSizeInBytes(u32(acc.componentType));
	const i32 stride = acc.ByteStride(view);
	const usize start = view.byteOffset + acc.byteOffset;
	if (size <= 0 || stride <= 0 || (acc.count > 0 && start + (acc.count - 1) * usize(stride) + usize(size) > buffer.data.size()))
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
			cr::MemCopy(&s, p, 2);
			outIndices[i] = s;
			break;
		}
		case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
			cr::MemCopy(&outIndices[i], p, 4);
			break;
		default:
			return false;
		}
	}
	return true;
}

i32 ConvertMesh(GltfContext& inoutCtx, i32 inMeshIndex)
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

		cr::Array<f32> pos, nrm, uv, tan;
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
			vert.Position = cr::MakeFloat3(&pos[v * 3]);
			if (hasNormals)
			{
				vert.Normal = cr::MakeFloat3(&nrm[v * 3]);
			}
			if (hasUVs)
			{
				vert.Uv = cr::MakeFloat2(&uv[v * 2]); // glTF UV origin is top-left, like cr::Image
			}
			if (hasTangents)
			{
				vert.Tangent = cr::MakeFloat4(&tan[v * 4]);
			}
			mesh.Vertices.push_back(vert);
		}
		needNormals |= !hasNormals;
		needTangents |= !hasTangents;

		cr::Array<u32> indices;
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
		i32 material = prim.material >= 0 ? inoutCtx.MaterialBase + prim.material
		                                  : inoutCtx.MaterialBase + i32(inoutCtx.Model.materials.size()); // default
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

	i32 index = i32(inoutCtx.SceneRef.Meshes.size());
	inoutCtx.SceneRef.Meshes.push_back(cr::Move(mesh));
	inoutCtx.Meshes[inMeshIndex] = index;
	return index;
}

cr::Float4x4 LocalTransform(const tinygltf::Node& inNode)
{
	if (inNode.matrix.size() == 16)
	{
		cr::Float4x4 m;
		for (i32 i = 0; i < 16; ++i)
		{
			cr::DataPtr(m)[i] = f32(inNode.matrix[i]); // both column-major
		}
		return m;
	}
	cr::Float4x4 m(1.0f);
	if (inNode.translation.size() == 3)
	{
		m = cr::Translate(m, ToVec3(inNode.translation, cr::Float3(0.0f)));
	}
	if (inNode.rotation.size() == 4)
	{
		cr::Quaternion q(f32(inNode.rotation[3]),
		                 f32(inNode.rotation[0]),
		                 f32(inNode.rotation[1]),
		                 f32(inNode.rotation[2])); // glTF stores x, y, z, w
		m *= cr::ToFloat4x4(q);
	}
	if (inNode.scale.size() == 3)
	{
		m = cr::Scale(m, ToVec3(inNode.scale, cr::Float3(1.0f)));
	}
	return m;
}

void VisitNode(GltfContext& inoutCtx, i32 inNodeIndex, const cr::Float4x4& inParent, i32 inDepth)
{
	if (inNodeIndex < 0 || inNodeIndex >= i32(inoutCtx.Model.nodes.size()) || inDepth > 64)
	{
		return; // guards bad files
	}
	const tinygltf::Node& node = inoutCtx.Model.nodes[inNodeIndex];
	cr::Float4x4 world = inParent * LocalTransform(node);

	if (node.mesh >= 0 && node.mesh < i32(inoutCtx.Model.meshes.size()))
	{
		inoutCtx.SceneRef.Instances.push_back({ConvertMesh(inoutCtx, node.mesh), world});
	}

	// KHR_lights_punctual: directional and point lights (spot lights become point lights).
	if (node.light >= 0 && node.light < i32(inoutCtx.Model.lights.size()))
	{
		const tinygltf::Light& gl = inoutCtx.Model.lights[node.light];
		Light light;
		light.Color = ToVec3(gl.color, cr::Float3(1.0f));
		light.Intensity = f32(gl.intensity);
		light.Position = cr::Float3(world[3]);
		light.Direction = cr::Normalize(-cr::Float3(world[2])); // glTF lights point down -Z
		light.Range = gl.range > 0.0 ? f32(gl.range) : 10.0f;
		light.Type = gl.type == "directional" ? LightType::eDIRECTIONAL : LightType::ePOINT;
		inoutCtx.SceneRef.Lights.push_back(light);
	}

	for (i32 child : node.children)
	{
		VisitNode(inoutCtx, child, world, inDepth + 1);
	}
}

} // namespace

bool LoadGltf(const cr::String& inPath, Scene& outScene)
{
	tinygltf::Model model;
	tinygltf::TinyGLTF loader;
	loader.SetImageLoader(LoadImageData, nullptr);
	cr::String err, warn;
	bool binary = cr::Path(inPath).extension() == ".glb";
	bool ok = binary ? loader.LoadBinaryFromFile(&model, &err, &warn, inPath) : loader.LoadASCIIFromFile(&model, &err, &warn, inPath);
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
	ctx.MaterialBase = i32(outScene.Materials.size());
	for (const tinygltf::Material& m : model.materials)
	{
		outScene.Materials.push_back(ConvertMaterial(ctx, m));
	}
	outScene.Materials.push_back(Material{.Name = "default"});

	i32 sceneIndex = model.defaultScene >= 0 ? model.defaultScene : (model.scenes.empty() ? -1 : 0);
	if (sceneIndex >= 0 && sceneIndex < i32(model.scenes.size()))
	{
		for (i32 node : model.scenes[sceneIndex].nodes)
		{
			VisitNode(ctx, node, cr::Float4x4(1.0f), 0);
		}
	}
	else
	{
		// No scene: draw every root node (nodes that are nobody's child).
		cr::Array<bool> isChild(model.nodes.size(), false);
		for (const tinygltf::Node& n : model.nodes)
		{
			for (i32 c : n.children)
			{
				if (c >= 0 && c < i32(isChild.size()))
				{
					isChild[c] = true;
				}
			}
		}
		for (usize i = 0; i < model.nodes.size(); ++i)
		{
			if (!isChild[i])
			{
				VisitNode(ctx, i32(i), cr::Float4x4(1.0f), 0);
			}
		}
	}
	return true;
}

} // namespace cr
