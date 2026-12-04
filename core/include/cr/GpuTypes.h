#pragma once

#include <glm/vec4.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cr {

// ---------------------------------------------------------------------------
// Handles: a plain id, 0 means "invalid". The render kernel owns the objects.
// ---------------------------------------------------------------------------
template <typename Tag>
struct Handle {
    uint32_t id = 0;
    bool IsValid() const { return id != 0; }
    explicit operator bool() const { return IsValid(); }
    bool operator==(const Handle&) const = default;
};

using BufferHandle = Handle<struct BufferTag>;
using TextureHandle = Handle<struct TextureTag>;
using SamplerHandle = Handle<struct SamplerTag>;
using ShaderHandle = Handle<struct ShaderTag>;
using PipelineHandle = Handle<struct PipelineTag>;
using FramebufferHandle = Handle<struct FramebufferTag>;

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
enum class BufferType { Vertex, Index, Uniform, Storage };

struct BufferDesc {
    BufferType type = BufferType::Vertex;
    size_t size = 0;
    const void* data = nullptr;   // optional initial contents
    bool dynamic = false;         // true if updated often with UpdateBuffer()
    std::string debugName;
};

// ---------------------------------------------------------------------------
// Textures and samplers
// ---------------------------------------------------------------------------
enum class TextureType { Tex2D, Tex2DArray, Cube };

enum class Format {
    Unknown,
    R8, RG8, RGBA8, RGBA8_sRGB,
    R16F, RG16F, RGBA16F,
    R32F, RG32F, RGBA32F,
    R32UI,
    Depth32F, Depth24Stencil8,
};

inline bool IsDepthFormat(Format f) { return f == Format::Depth32F || f == Format::Depth24Stencil8; }

enum TextureUsage : uint32_t {
    TextureUsage_Sampled = 1 << 0,
    TextureUsage_RenderTarget = 1 << 1,   // color or depth attachment
    TextureUsage_Storage = 1 << 2,        // image load/store
};

struct TextureDesc {
    TextureType type = TextureType::Tex2D;
    Format format = Format::RGBA8;
    int width = 1;
    int height = 1;
    int layers = 1;        // array layers (Tex2DArray), 6 for cube maps
    int mipLevels = 1;     // 0 = full mip chain
    uint32_t usage = TextureUsage_Sampled;
    const void* data = nullptr;   // optional mip 0 / layer 0 contents
    std::string debugName;
};

enum class Filter { Nearest, Linear };
enum class AddressMode { Repeat, ClampToEdge, ClampToBorder, MirroredRepeat };
enum class CompareOp { Never, Less, LessEqual, Equal, GreaterEqual, Greater, NotEqual, Always };

struct SamplerDesc {
    Filter minFilter = Filter::Linear;
    Filter magFilter = Filter::Linear;
    bool mipmaps = true;
    AddressMode address = AddressMode::Repeat;
    float maxAnisotropy = 1.0f;
    bool compare = false;                 // depth comparison (shadow samplers)
    CompareOp compareOp = CompareOp::LessEqual;
    glm::vec4 borderColor{1.0f};
};

// ---------------------------------------------------------------------------
// Shaders and pipelines
// ---------------------------------------------------------------------------
// Source code in the language of the active backend (see IRenderDevice::ShaderLanguage()).
// A graphics shader has vertex + fragment, a compute shader only compute.
struct ShaderDesc {
    std::string vertex;
    std::string fragment;
    std::string compute;
    std::string debugName;
};

enum class VertexFormat { Float, Float2, Float3, Float4 };

struct VertexAttribute {
    uint32_t location = 0;
    VertexFormat format = VertexFormat::Float3;
    uint32_t offset = 0;
};

struct VertexLayout {
    std::vector<VertexAttribute> attributes;
    uint32_t stride = 0;
};

enum class PrimitiveType { Triangles, Lines, Points };
enum class CullMode { None, Back, Front };
enum class BlendMode { Opaque, Alpha, Additive };

struct PipelineDesc {
    ShaderHandle shader;
    VertexLayout vertexLayout;
    PrimitiveType primitive = PrimitiveType::Triangles;
    CullMode cull = CullMode::Back;
    bool depthTest = true;
    bool depthWrite = true;
    CompareOp depthCompare = CompareOp::LessEqual;
    BlendMode blend = BlendMode::Opaque;
    bool colorWrite = true;
    float depthBiasConstant = 0.0f;   // polygon offset units
    float depthBiasSlope = 0.0f;      // polygon offset factor
    std::string debugName;
};

// ---------------------------------------------------------------------------
// Render targets and passes
// ---------------------------------------------------------------------------
struct FramebufferDesc {
    std::vector<TextureHandle> colors;
    TextureHandle depth;
    int depthLayer = -1;   // >= 0: attach a single layer of an array/cube depth texture
    std::string debugName;
};

struct Viewport {
    int x = 0, y = 0, width = 0, height = 0;   // width/height 0 = whole target
};

struct PassDesc {
    FramebufferHandle framebuffer;   // invalid = the window back buffer
    bool clearColor = true;
    bool clearDepth = true;
    glm::vec4 color{0.0f, 0.0f, 0.0f, 1.0f};
    float depth = 1.0f;
    Viewport viewport;
    std::string debugName;
};

enum class IndexType { UInt16, UInt32 };

struct DeviceCaps {
    std::string apiName;
    std::string deviceName;
    bool rasterization = false;   // implements the raster part of IRenderDevice
    bool computeShaders = false;
    int maxTextureSize = 0;
};

} // namespace cr
