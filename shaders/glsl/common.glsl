// Shared declarations for the ForwardRenderer. Mirrors the structs in core/src/ForwardRenderer.cpp.
// Slots: uniform buffers 0..3, textures 0..9 (see ForwardRenderer.h).

layout(std140, binding = 0) uniform FrameBlock {
    mat4 view;
    mat4 projection;
    mat4 viewProj;
    mat4 sunViewProj;
    vec4 cameraPosition;
    vec4 ambient;        // rgb, w = exposure
    vec4 sunDirection;   // direction the light travels
    vec4 sunColor;       // w = 1 if there is a sun
    vec4 shadowParams;   // x = 1/size, y = point light count, w = shadows enabled
    mat4 invViewProj;    // clip -> world (glass: background position from the opaque depth)
    vec4 ibl;            // x = 1 when lit by the environment, y = last roughness mip, z = DFG table size, w = diffuse mip
    vec4 display;        // x = gamma, y = 1 / gamma, z = debug view (cr::DebugView, 0 = lit), w = tone mapper (cr::ToneMapper)
} frame;

layout(std140, binding = 1) uniform ObjectBlock {
    mat4 model;
    mat4 normalMatrix;
    vec4 boundingSphere; // world centre, w = radius (glass refraction model)
} object;

layout(std140, binding = 2) uniform MaterialBlock {
    vec4 baseColor;  // rgb, a = opacity
    vec4 emissive;   // rgb, a = ambient occlusion
    vec4 params;     // x = transmission (glass), y = index of refraction, z = 1 if alpha blended
    vec4 surface;    // x = metallic, y = roughness, z = reflectance
} material;

#define MAX_POINT_LIGHTS 8
struct PointLight {
    vec4 positionRange;
    vec4 colorIntensity;
};

layout(std140, binding = 3) uniform LightsBlock {
    PointLight pointLights[MAX_POINT_LIGHTS];
} lights;
