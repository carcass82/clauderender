#include "cr/ForwardRenderer.h"

#include "Ibl.h"
#include "cr/Log.h"
#include "cr/ShaderLibrary.h"

#include <glm/exponential.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace cr
{

namespace
{

// Uniform-buffer range binding offsets must be aligned. 256 is the largest value
// required by common GPUs (GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT / Vulkan minUniformBufferOffsetAlignment).
constexpr size_t kUniformAlign = 256;

// RGBA16F texels (alpha 1) for UpdateTexture.
void PackHalf(const glm::vec3* colors, size_t count, std::vector<uint16_t>& out)
{
	out.resize(count * 4);
	for (size_t i = 0; i < count; ++i)
	{
		const uint64_t packed = glm::packHalf4x16(glm::vec4(colors[i], 1.0f));
		std::memcpy(&out[i * 4], &packed, sizeof(packed));
	}
}

// --- std140 layouts, mirrored in shaders/glsl/common.glsl ---
struct FrameData
{
	glm::mat4 view;
	glm::mat4 projection;
	glm::mat4 viewProj;
	glm::mat4 sunViewProj;
	glm::vec4 cameraPosition; // xyz
	glm::vec4 ambient;        // rgb, w = exposure
	glm::vec4 sunDirection;   // xyz = direction the light travels
	glm::vec4 sunColor;       // rgb = color * intensity, w = 1 if there is a sun
	glm::vec4 shadowParams;   // x = 1 / shadow map size, y = point light count, w = shadows enabled
	glm::mat4 invViewProj;
	glm::vec4 ibl; // x = 1 when lit by the environment; yzw: constants of Ibl.h
};

struct ObjectData
{
	glm::mat4 model;
	glm::mat4 normalMatrix;
	glm::vec4 boundingSphere; // world centre, w = radius
};

struct MaterialData
{
	glm::vec4 diffuse;  // rgb, a = opacity
	glm::vec4 specular; // rgb, a = shininess
	glm::vec4 emissive; // rgb
	glm::vec4 params;   // x = transmission, y = ior, z = 1 if alpha blended
};

struct PointLightData
{
	glm::vec4 positionRange;  // xyz, w = range
	glm::vec4 colorIntensity; // rgb * intensity
};

struct LightsData
{
	PointLightData points[ForwardRenderer::kMaxPointLights];
};

static_assert(sizeof(ObjectData) <= kUniformAlign && sizeof(MaterialData) <= kUniformAlign);

TextureHandle CreateTextureFromImage(IRenderDevice& device, const Image& image, bool srgb)
{
	TextureDesc desc;
	desc.format = srgb ? Format::RGBA8_sRGB : Format::RGBA8;
	desc.width = image.width;
	desc.height = image.height;
	desc.mipLevels = 0;
	desc.data = image.pixels.data();
	desc.debugName = image.path;
	TextureHandle tex = device.CreateTexture(desc);
	device.GenerateMips(tex);
	return tex;
}

} // namespace

VertexLayout StandardVertexLayout()
{
	VertexLayout layout;
	layout.stride = sizeof(Vertex);
	layout.attributes = {
		{0, VertexFormat::Float3, uint32_t(offsetof(Vertex, position))},
		{1, VertexFormat::Float3, uint32_t(offsetof(Vertex, normal))},
		{2, VertexFormat::Float2, uint32_t(offsetof(Vertex, uv))},
		{3, VertexFormat::Float4, uint32_t(offsetof(Vertex, tangent))},
	};
	return layout;
}

ForwardRenderer::ForwardRenderer(IRenderDevice& device)
	: m_device(device)
{
}

ForwardRenderer::~ForwardRenderer()
{
	ReleaseScene();
	m_device.DestroyTexture(m_whiteTexture);
	m_device.DestroyTexture(m_flatNormalTexture);
	m_device.DestroySampler(m_skySampler);
	m_device.DestroySampler(m_cubeMipSampler);
	m_device.DestroyTexture(m_blackCube);
	m_device.DestroyPipeline(m_skyPipeline);
	m_device.DestroyShader(m_skyShader);
	m_device.DestroySampler(m_linearSampler);
	m_device.DestroySampler(m_shadowSampler);
	m_device.DestroyBuffer(m_frameBuffer);
	m_device.DestroyBuffer(m_lightsBuffer);
	m_device.DestroyFramebuffer(m_shadowFramebuffer);
	m_device.DestroyTexture(m_shadowMap);
	m_device.DestroyPipeline(m_shadowPipeline);
	m_device.DestroyPipeline(m_forwardPipeline);
	m_device.DestroyShader(m_shadowShader);
	m_device.DestroyShader(m_forwardShader);
	m_device.DestroyPipeline(m_blendPipeline);
	m_device.DestroyPipeline(m_glassPipeline);
	m_device.DestroyPipeline(m_compositePipeline);
	m_device.DestroyShader(m_compositeShader);
	m_device.DestroyBuffer(m_fullscreenTriangle);
	m_device.DestroySampler(m_screenSampler);
	m_device.DestroySampler(m_pointSampler);
	m_device.DestroyFramebuffer(m_opaqueFramebuffer);
	m_device.DestroyTexture(m_opaqueColor);
	m_device.DestroyTexture(m_opaqueDepth);
}

bool ForwardRenderer::Init()
{
	if (!m_device.Caps().rasterization)
	{
		LogError("ForwardRenderer: render kernel '{}' does not support rasterization",
		         m_device.Caps().apiName);
		return false;
	}

	// Default textures: used when a material has no texture of that kind.
	Image white = Image::Solid(255, 255, 255);
	Image flatNormal = Image::Solid(128, 128, 255);
	m_whiteTexture = CreateTextureFromImage(m_device, white, false);
	m_flatNormalTexture = CreateTextureFromImage(m_device, flatNormal, false);
	// Cube slots need a cube even without an environment.
	m_blackCube = m_device.CreateTexture({.type = TextureType::Cube,
	                                      .format = Format::RGBA16F,
	                                      .width = 1,
	                                      .height = 1,
	                                      .layers = 6,
	                                      .debugName = "BlackCube"});
	const uint16_t black[4] = {};
	for (int face = 0; face < 6; ++face)
	{
		m_device.UpdateTexture(m_blackCube, black, 0, face);
	}
	m_cubeMipSampler = m_device.CreateSampler({.address = AddressMode::ClampToEdge});

	m_linearSampler = m_device.CreateSampler({.maxAnisotropy = 8.0f});
	m_shadowSampler = m_device.CreateSampler({.mipmaps = false,
	                                          .address = AddressMode::ClampToBorder,
	                                          .compare = true,
	                                          .compareOp = CompareOp::LessEqual,
	                                          .borderColor = glm::vec4(1.0f)});

	m_frameBuffer = m_device.CreateBuffer(
		{BufferType::Uniform, sizeof(FrameData), nullptr, true, "FrameData"});
	m_lightsBuffer = m_device.CreateBuffer(
		{BufferType::Uniform, sizeof(LightsData), nullptr, true, "LightsData"});

	m_forwardShader = LoadShader(m_device, "forward");
	m_shadowShader = LoadShader(m_device, "shadow");
	if (!m_forwardShader || !m_shadowShader)
	{
		return false;
	}

	PipelineDesc forward;
	forward.shader = m_forwardShader;
	forward.vertexLayout = StandardVertexLayout();
	forward.debugName = "forward";
	m_forwardPipeline = m_device.CreatePipeline(forward);

	PipelineDesc shadow;
	shadow.shader = m_shadowShader;
	shadow.vertexLayout = StandardVertexLayout();
	shadow.colorWrite = false;
	shadow.cull = CullMode::None; // the ground plane is single sided
	shadow.depthBiasConstant = settings.shadowBiasConstant;
	shadow.depthBiasSlope = settings.shadowBiasSlope;
	shadow.debugName = "shadow";
	m_shadowPipeline = m_device.CreatePipeline(shadow);

	return m_forwardPipeline && m_shadowPipeline;
}

void ForwardRenderer::ReleaseScene()
{
	for (GpuMesh& mesh : m_meshes)
	{
		m_device.DestroyBuffer(mesh.vertexBuffer);
		m_device.DestroyBuffer(mesh.indexBuffer);
	}
	for (TextureHandle tex : m_textures)
	{
		m_device.DestroyTexture(tex);
	}
	m_device.DestroyBuffer(m_objectBuffer);
	m_device.DestroyBuffer(m_materialBuffer);
	m_device.DestroyTexture(m_skyTexture);
	m_skyTexture = {};
	m_device.DestroyTexture(m_prefiltered);
	m_device.DestroyTexture(m_iblTable);
	m_prefiltered = {};
	m_iblTable = {};
	m_meshes.clear();
	m_textures.clear();
	m_materials.clear();
	m_objectBuffer = {};
	m_materialBuffer = {};
	m_objectCapacity = 0;
	m_scene = nullptr;
}

void ForwardRenderer::SetScene(const Scene& scene)
{
	ReleaseScene();
	m_scene = &scene;
	m_hasTranslucent = m_hasGlass = false;

	for (const MeshData& mesh : scene.meshes)
	{
		GpuMesh gpu;
		gpu.vertexBuffer = m_device.CreateBuffer({BufferType::Vertex,
		                                          mesh.vertices.size() * sizeof(Vertex),
		                                          mesh.vertices.data(),
		                                          false,
		                                          mesh.name});
		gpu.indexBuffer = m_device.CreateBuffer({BufferType::Index,
		                                         mesh.indices.size() * sizeof(uint32_t),
		                                         mesh.indices.data(),
		                                         false,
		                                         mesh.name});
		gpu.subMeshes = mesh.subMeshes;
		m_meshes.push_back(std::move(gpu));
	}

	// Images are sRGB only when used as diffuse maps.
	std::vector<bool> isColor(scene.images.size(), false);
	for (const Material& m : scene.materials)
	{
		if (m.diffuseTexture >= 0)
		{
			isColor[m.diffuseTexture] = true;
		}
	}
	for (size_t i = 0; i < scene.images.size(); ++i)
	{
		m_textures.push_back(CreateTextureFromImage(m_device, scene.images[i], isColor[i]));
	}

	std::vector<uint8_t> materialBytes(std::max<size_t>(scene.materials.size(), 1) * kUniformAlign,
	                                   0);
	for (size_t i = 0; i < scene.materials.size(); ++i)
	{
		const Material& m = scene.materials[i];
		MaterialData data{glm::vec4(m.diffuse, m.opacity),
		                  glm::vec4(m.specular, m.shininess),
		                  glm::vec4(m.emissive, 0.0f),
		                  glm::vec4(m.transmission, m.ior, m.blend ? 1.0f : 0.0f, 0.0f)};
		m_hasTranslucent = m_hasTranslucent || m.IsTranslucent();
		m_hasGlass = m_hasGlass || m.transmission > 0.0f;
		std::memcpy(materialBytes.data() + i * kUniformAlign, &data, sizeof(data));

		auto pick = [&](int index, TextureHandle fallback)
		{ return index >= 0 ? m_textures[index] : fallback; };
		m_materials.push_back({pick(m.diffuseTexture, m_whiteTexture),
		                       pick(m.normalTexture, m_flatNormalTexture),
		                       pick(m.specularTexture, m_whiteTexture)});
	}
	m_materialBuffer = m_device.CreateBuffer(
		{BufferType::Uniform, materialBytes.size(), materialBytes.data(), false, "MaterialData"});

	if (scene.environment.IsValid())
	{
		CreateSky(scene.environment);
		CreateIbl(scene.environment);
	}

	// Translucency resources, created the first time a scene needs them.
	if (m_hasTranslucent && !m_blendPipeline)
	{
		PipelineDesc blend;
		blend.shader = m_forwardShader;
		blend.vertexLayout = StandardVertexLayout();
		blend.depthWrite = false;
		blend.blend = BlendMode::Alpha;
		blend.debugName = "forward blend";
		m_blendPipeline = m_device.CreatePipeline(blend);
		PipelineDesc glass = blend;
		glass.blend = BlendMode::Opaque; // the shader composes the refracted background itself
		glass.debugName = "forward glass";
		m_glassPipeline = m_device.CreatePipeline(glass);
	}
	if (m_hasGlass && !m_compositePipeline)
	{
		m_compositeShader = LoadShader(m_device, "composite");
		EnsureFullscreenTriangle();
		m_screenSampler = m_device.CreateSampler(
			{.mipmaps = false, .address = AddressMode::ClampToEdge});
		m_pointSampler = m_device.CreateSampler({.minFilter = Filter::Nearest,
		                                         .magFilter = Filter::Nearest,
		                                         .mipmaps = false,
		                                         .address = AddressMode::ClampToEdge});
		PipelineDesc composite;
		composite.shader = m_compositeShader;
		composite.vertexLayout = {{{0, VertexFormat::Float3, 0}}, 12};
		composite.cull = CullMode::None;
		composite.depthCompare = CompareOp::Always; // writes the opaque depth everywhere
		composite.debugName = "composite";
		if (m_compositeShader)
		{
			m_compositePipeline = m_device.CreatePipeline(composite);
		}
		if (!m_compositePipeline)
		{
			LogError(
				"ForwardRenderer: composite pass unavailable, glass is drawn without refraction");
		}
	}
}

void ForwardRenderer::EnsureFullscreenTriangle()
{
	if (!m_fullscreenTriangle)
	{
		const float triangle[] = {-1, -1, 0, 3, -1, 0, -1, 3, 0};
		m_fullscreenTriangle = m_device.CreateBuffer(
			{BufferType::Vertex, sizeof(triangle), triangle, false, "FullscreenTriangle"});
	}
}

void ForwardRenderer::CreateSky(const Environment& environment)
{
	if (!m_skyPipeline)
	{
		EnsureFullscreenTriangle();
		m_skyShader = LoadShader(m_device, "sky");
		PipelineDesc sky;
		sky.shader = m_skyShader;
		sky.vertexLayout = {{{0, VertexFormat::Float3, 0}}, 12};
		sky.cull = CullMode::None;
		sky.depthTest = false; // drawn first, behind everything
		sky.depthWrite = false;
		sky.debugName = "sky";
		if (m_skyShader)
		{
			m_skyPipeline = m_device.CreatePipeline(sky);
		}
		m_skySampler = m_device.CreateSampler(
			{.mipmaps = false, .address = AddressMode::ClampToEdge});
	}
	m_skyTexture = m_device.CreateTexture({.type = TextureType::Cube,
	                                       .format = Format::RGBA16F,
	                                       .width = environment.size,
	                                       .height = environment.size,
	                                       .layers = 6,
	                                       .debugName = "Environment"});
	if (!m_skyPipeline || !m_skyTexture)
	{
		LogError("ForwardRenderer: the sky cannot be drawn");
		return;
	}
	const size_t faceTexels = size_t(environment.size) * environment.size;
	std::vector<uint16_t> half;
	for (int face = 0; face < 6; ++face)
	{
		PackHalf(&environment.texels[faceTexels * face], faceTexels, half);
		m_device.UpdateTexture(m_skyTexture, half.data(), 0, face);
	}
}

void ForwardRenderer::CreateIbl(const Environment& environment)
{
	const Ibl ibl = BuildIbl(environment);
	m_prefiltered = m_device.CreateTexture({.type = TextureType::Cube,
	                                        .format = Format::RGBA16F,
	                                        .width = kIblSize,
	                                        .height = kIblSize,
	                                        .layers = 6,
	                                        .mipLevels = kIblLevels,
	                                        .debugName = "Prefiltered"});
	m_iblTable = m_device.CreateTexture({.format = Format::RGBA16F,
	                                     .width = kIblTableSize,
	                                     .height = kIblTableSize,
	                                     .debugName = "IblTable"});
	if (!m_prefiltered || !m_iblTable)
	{
		LogError("ForwardRenderer: no image based lighting");
		return;
	}
	std::vector<uint16_t> half;
	for (int level = 0; level < kIblLevels; ++level)
	{
		const size_t faceTexels = size_t(kIblSize >> level) * (kIblSize >> level);
		for (int face = 0; face < 6; ++face)
		{
			PackHalf(&ibl.prefiltered[size_t(level)][faceTexels * face], faceTexels, half);
			m_device.UpdateTexture(m_prefiltered, half.data(), level, face);
		}
	}
	const std::vector<glm::vec3> grey(ibl.table.begin(), ibl.table.end());
	PackHalf(grey.data(), grey.size(), half);
	m_device.UpdateTexture(m_iblTable, half.data(), 0, 0);
}

void ForwardRenderer::BindIbl()
{
	const bool ready = m_prefiltered && m_iblTable;
	m_device.BindTexture(kPrefilteredTexSlot, ready ? m_prefiltered : m_blackCube, m_cubeMipSampler);
	// One mip only in the table, so the mipmapped clamped sampler serves it too.
	m_device.BindTexture(kIblTableTexSlot, ready ? m_iblTable : m_whiteTexture, m_cubeMipSampler);
}

// Inside a pass, before any geometry. Needs the frame data of UpdateFrameData().
void ForwardRenderer::DrawSky()
{
	if (!m_skyTexture || !m_skyPipeline)
	{
		return;
	}
	m_device.SetPipeline(m_skyPipeline);
	m_device.BindUniformBuffer(kFrameSlot, m_frameBuffer);
	m_device.BindTexture(0, m_skyTexture, m_skySampler);
	m_device.SetVertexBuffer(m_fullscreenTriangle);
	m_device.Draw(3);
}

bool ForwardRenderer::IsTranslucent(int materialIndex) const
{
	return materialIndex >= 0 && materialIndex < int(m_scene->materials.size())
	       && m_scene->materials[size_t(materialIndex)].IsTranslucent();
}

bool ForwardRenderer::IsGlass(int materialIndex) const
{
	return materialIndex >= 0 && materialIndex < int(m_scene->materials.size())
	       && m_scene->materials[size_t(materialIndex)].transmission > 0.0f;
}

const Light* ForwardRenderer::FindSun() const
{
	for (const Light& light : m_scene->lights)
	{
		if (light.type == LightType::Directional)
		{
			return &light;
		}
	}
	return nullptr;
}

glm::mat4 ForwardRenderer::ComputeSunViewProj() const
{
	const Light* sun = FindSun();
	Bounds bounds = m_scene->ComputeBounds();
	if (!sun || !bounds.IsValid())
	{
		return glm::mat4(1.0f);
	}

	// An orthographic projection enclosing the whole scene bounding sphere.
	glm::vec3 center = bounds.Center();
	float radius = std::max(glm::length(bounds.Extent()) * 0.5f, 0.01f);
	glm::vec3 dir = glm::normalize(sun->direction);
	glm::vec3 up = std::abs(dir.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
	glm::mat4 view = glm::lookAt(center - dir * radius * 2.0f, center, up);
	glm::mat4 proj = glm::ortho(-radius, radius, -radius, radius, radius, radius * 3.0f);
	return proj * view;
}

void ForwardRenderer::UpdateFrameData(const Camera& camera)
{
	m_sunViewProj = ComputeSunViewProj();
	const Light* sun = FindSun();

	LightsData lights{};
	int pointCount = 0;
	for (const Light& light : m_scene->lights)
	{
		if (light.type != LightType::Point || pointCount == kMaxPointLights)
		{
			continue;
		}
		lights.points[pointCount++] = {glm::vec4(light.position, light.range),
		                               glm::vec4(light.color * light.intensity, 0.0f)};
	}
	m_device.UpdateBuffer(m_lightsBuffer, &lights, sizeof(lights));

	FrameData frame{};
	frame.view = camera.View();
	frame.projection = camera.Projection();
	frame.viewProj = frame.projection * frame.view;
	frame.invViewProj = glm::inverse(frame.viewProj);
	frame.sunViewProj = m_sunViewProj;
	frame.cameraPosition = glm::vec4(camera.position, 1.0f);
	frame.ambient = glm::vec4(m_scene->ambient, m_scene->exposure);
	frame.ibl = glm::vec4(m_prefiltered && m_iblTable ? 1.0f : 0.0f,
	                      float(kIblLevels - 1),
	                      float(kIblTableSize),
	                      float(kIblMaxExponentLog2));
	if (sun)
	{
		frame.sunDirection = glm::vec4(glm::normalize(sun->direction), 0.0f);
		frame.sunColor = glm::vec4(sun->color * sun->intensity, 1.0f);
	}
	bool shadows = settings.shadows && sun && sun->castShadows;
	frame.shadowParams = glm::vec4(1.0f / float(settings.shadowMapSize),
	                               float(pointCount),
	                               0.0f,
	                               shadows ? 1.0f : 0.0f);
	m_device.UpdateBuffer(m_frameBuffer, &frame, sizeof(frame));

	// Per-instance transforms, one aligned slot each.
	size_t count = std::max<size_t>(m_scene->instances.size(), 1);
	if (count > m_objectCapacity)
	{
		m_device.DestroyBuffer(m_objectBuffer);
		m_objectBuffer = m_device.CreateBuffer(
			{BufferType::Uniform, count * kUniformAlign, nullptr, true, "ObjectData"});
		m_objectCapacity = count;
	}
	std::vector<uint8_t> bytes(count * kUniformAlign, 0);
	for (size_t i = 0; i < m_scene->instances.size(); ++i)
	{
		const glm::mat4& model = m_scene->instances[i].transform;
		const Bounds& b = m_scene->meshes[m_scene->instances[i].meshIndex].bounds;
		// shortcut: sphere of the largest half extent, exact for spheres; fine as a glass thickness guess.
		const float scale = std::max({glm::length(glm::vec3(model[0])),
		                              glm::length(glm::vec3(model[1])),
		                              glm::length(glm::vec3(model[2]))});
		const glm::vec3 half = b.IsValid() ? b.Extent() * 0.5f : glm::vec3(0.0f);
		const glm::vec3 center = b.IsValid() ? glm::vec3(model * glm::vec4(b.Center(), 1.0f))
		                                     : glm::vec3(model[3]);
		ObjectData data{model,
		                glm::transpose(glm::inverse(model)),
		                glm::vec4(center, std::max({half.x, half.y, half.z}) * scale)};
		std::memcpy(bytes.data() + i * kUniformAlign, &data, sizeof(data));
	}
	m_device.UpdateBuffer(m_objectBuffer, bytes.data(), bytes.size());
}

void ForwardRenderer::DrawScene(bool bindMaterials, DrawFilter filter)
{
	for (size_t i = 0; i < m_scene->instances.size(); ++i)
	{
		const GpuMesh& mesh = m_meshes[m_scene->instances[i].meshIndex];
		for (const SubMesh& sub : mesh.subMeshes)
		{
			if (filter != DrawFilter::All
			    && IsTranslucent(sub.materialIndex) != (filter == DrawFilter::Translucent))
			{
				continue;
			}
			DrawSubMesh(i, sub, bindMaterials);
		}
	}
}

void ForwardRenderer::DrawSubMesh(size_t instance, const SubMesh& sub, bool bindMaterials)
{
	const GpuMesh& mesh = m_meshes[m_scene->instances[instance].meshIndex];
	m_device.BindUniformBuffer(kObjectSlot,
	                           m_objectBuffer,
	                           instance * kUniformAlign,
	                           sizeof(ObjectData));
	m_device.SetVertexBuffer(mesh.vertexBuffer);
	m_device.SetIndexBuffer(mesh.indexBuffer, IndexType::UInt32);
	if (bindMaterials)
	{
		int m = std::clamp(sub.materialIndex, 0, int(m_materials.size()) - 1);
		const GpuMaterial& mat = m_materials[m];
		m_device.BindUniformBuffer(kMaterialSlot,
		                           m_materialBuffer,
		                           m * kUniformAlign,
		                           sizeof(MaterialData));
		m_device.BindTexture(kDiffuseTexSlot, mat.diffuse, m_linearSampler);
		m_device.BindTexture(kNormalTexSlot, mat.normal, m_linearSampler);
		m_device.BindTexture(kSpecularTexSlot, mat.specular, m_linearSampler);
	}
	m_device.DrawIndexed(sub.indexCount, sub.firstIndex);
}

// Translucent sub-meshes, farthest first (by the centre of the instance's bounds).
void ForwardRenderer::DrawTranslucent(const Camera& camera)
{
	std::vector<TranslucentDraw> draws;
	for (size_t i = 0; i < m_scene->instances.size(); ++i)
	{
		const MeshInstance& inst = m_scene->instances[i];
		const MeshData& mesh = m_scene->meshes[inst.meshIndex];
		const glm::vec3 center(inst.transform * glm::vec4(mesh.bounds.Center(), 1.0f));
		const float distance = glm::length(center - camera.position);
		for (size_t s = 0; s < mesh.subMeshes.size(); ++s)
		{
			if (IsTranslucent(mesh.subMeshes[s].materialIndex))
			{
				draws.push_back({distance, i, s});
			}
		}
	}
	std::stable_sort(draws.begin(),
	                 draws.end(),
	                 [](const TranslucentDraw& a, const TranslucentDraw& b)
	                 { return a.distance > b.distance; });
	for (const TranslucentDraw& d : draws)
	{
		const SubMesh& sub = m_meshes[m_scene->instances[d.instance].meshIndex].subMeshes[d.subMesh];
		m_device.SetPipeline(IsGlass(sub.materialIndex) ? m_glassPipeline : m_blendPipeline);
		DrawSubMesh(d.instance, sub, true);
	}
}

bool ForwardRenderer::EnsureOpaqueTarget()
{
	const glm::ivec2 size = m_device.BackbufferSize();
	if (size.x <= 0 || size.y <= 0)
	{
		return false;
	}
	if (size == m_opaqueSize && m_opaqueFramebuffer)
	{
		return true;
	}
	m_device.DestroyFramebuffer(m_opaqueFramebuffer);
	m_device.DestroyTexture(m_opaqueColor);
	m_device.DestroyTexture(m_opaqueDepth);
	const uint32_t usage = TextureUsage_Sampled | TextureUsage_RenderTarget;
	m_opaqueColor = m_device.CreateTexture({.format = Format::RGBA8,
	                                        .width = size.x,
	                                        .height = size.y,
	                                        .usage = usage,
	                                        .debugName = "OpaqueColor"});
	m_opaqueDepth = m_device.CreateTexture({.format = Format::Depth32F,
	                                        .width = size.x,
	                                        .height = size.y,
	                                        .usage = usage,
	                                        .debugName = "OpaqueDepth"});
	m_opaqueFramebuffer = m_device.CreateFramebuffer(
		{.colors = {m_opaqueColor}, .depth = m_opaqueDepth, .debugName = "Opaque"});
	m_opaqueSize = size;
	return bool(m_opaqueFramebuffer);
}

void ForwardRenderer::RenderTranslucentPasses(const Camera& camera)
{
	auto bindFrame = [&]
	{
		m_device.SetPipeline(m_forwardPipeline);
		m_device.BindUniformBuffer(kFrameSlot, m_frameBuffer);
		m_device.BindUniformBuffer(kLightsSlot, m_lightsBuffer);
		m_device.BindTexture(kShadowTexSlot, m_shadowMap, m_shadowSampler);
		BindIbl();
		m_device.BindTexture(kSceneColorTexSlot, m_whiteTexture, m_linearSampler);
		m_device.BindTexture(kSceneDepthTexSlot, m_whiteTexture, m_linearSampler);
	};

	if (m_hasGlass && m_compositePipeline && EnsureOpaqueTarget())
	{
		m_device.BeginPass(
			{.framebuffer = m_opaqueFramebuffer, .color = ClearColor(), .debugName = "Opaque"});
		DrawSky();
		bindFrame();
		DrawScene(true, DrawFilter::Opaque);
		m_device.EndPass();

		m_device.BeginPass({.color = ClearColor(), .debugName = "Translucent"});
		m_device.SetPipeline(m_compositePipeline);
		m_device.BindTexture(0, m_opaqueColor, m_pointSampler);
		m_device.BindTexture(1, m_opaqueDepth, m_pointSampler);
		m_device.SetVertexBuffer(m_fullscreenTriangle);
		m_device.Draw(3);
		bindFrame();
		m_device.BindTexture(kSceneColorTexSlot, m_opaqueColor, m_screenSampler);
		m_device.BindTexture(kSceneDepthTexSlot, m_opaqueDepth, m_pointSampler);
	}
	else
	{
		m_device.BeginPass({.color = ClearColor(), .debugName = "Forward"});
		DrawSky();
		bindFrame();
		DrawScene(true, DrawFilter::Opaque);
	}
	DrawTranslucent(camera);
	m_device.EndPass();
}

void ForwardRenderer::RenderShadowPass()
{
	if (m_shadowMapSizeInUse != settings.shadowMapSize)
	{
		m_device.DestroyFramebuffer(m_shadowFramebuffer);
		m_device.DestroyTexture(m_shadowMap);
		m_shadowMap = m_device.CreateTexture(
			{.format = Format::Depth32F,
			 .width = settings.shadowMapSize,
			 .height = settings.shadowMapSize,
			 .usage = TextureUsage_Sampled | TextureUsage_RenderTarget,
			 .debugName = "ShadowMap"});
		m_shadowFramebuffer = m_device.CreateFramebuffer(
			{.depth = m_shadowMap, .debugName = "ShadowMap"});
		m_shadowMapSizeInUse = settings.shadowMapSize;
	}

	m_device.BeginPass(
		{.framebuffer = m_shadowFramebuffer, .clearColor = false, .debugName = "Shadow"});
	m_device.SetPipeline(m_shadowPipeline);
	m_device.BindUniformBuffer(kFrameSlot, m_frameBuffer);
	DrawScene(false);
	m_device.EndPass();
}

glm::vec4 ForwardRenderer::ClearColor() const
{
	if (m_scene && m_scene->background)
	{
		// Same tone map + gamma as forward.frag, so the sky matches the path tracer's.
		const glm::vec3 exposed = *m_scene->background * m_scene->exposure;
		glm::vec3 c = exposed / (1.0f + exposed);
		return glm::vec4(glm::pow(c, glm::vec3(1.0f / 2.2f)), 1.0f);
	}
	return settings.clearColor;
}

void ForwardRenderer::RenderMainPass(const Camera& /*camera*/)
{
	m_device.BeginPass({.color = ClearColor(), .debugName = "Forward"});
	DrawSky();
	m_device.SetPipeline(m_forwardPipeline);
	m_device.BindUniformBuffer(kFrameSlot, m_frameBuffer);
	m_device.BindUniformBuffer(kLightsSlot, m_lightsBuffer);
	m_device.BindTexture(kShadowTexSlot, m_shadowMap, m_shadowSampler);
	BindIbl();
	m_device.BindTexture(kSceneColorTexSlot,
	                     m_whiteTexture,
	                     m_linearSampler); // declared by forward.frag
	m_device.BindTexture(kSceneDepthTexSlot, m_whiteTexture, m_linearSampler);
	DrawScene(true);
	m_device.EndPass();
}

void ForwardRenderer::Render(const Camera& camera)
{
	if (!m_scene)
	{
		m_device.BeginPass({.color = ClearColor()});
		m_device.EndPass();
		return;
	}
	UpdateFrameData(camera);
	// The shadow map always exists, so the main pass can bind it even with shadows off.
	if (!m_shadowMap || (settings.shadows && FindSun() && FindSun()->castShadows))
	{
		RenderShadowPass();
	}
	if (m_hasTranslucent)
	{
		RenderTranslucentPasses(camera);
	}
	else
	{
		RenderMainPass(camera);
	}
}

} // namespace cr
