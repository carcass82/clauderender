// Shared declarations for the ForwardRenderer. Mirrors the structs in core/src/ForwardRenderer.cpp.
// Slots: uniform buffers 0..3, textures 0..7 (see ForwardRenderer::Slots).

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
    vec4 ibl;            // x = 1 when lit by the environment, y = last IBL mip, z = table size, w = log2 of mip 0 exponent
    vec4 display;        // x = gamma, y = 1 / gamma
} frame;

layout(std140, binding = 1) uniform ObjectBlock {
    mat4 model;
    mat4 normalMatrix;
    vec4 boundingSphere; // world centre, w = radius (glass refraction model)
} object;

layout(std140, binding = 2) uniform MaterialBlock {
    vec4 diffuse;    // rgb, a = opacity
    vec4 specular;   // rgb, a = shininess
    vec4 emissive;
    vec4 params;     // x = transmission (glass), y = index of refraction, z = 1 if alpha blended
} material;

#define MAX_POINT_LIGHTS 8
struct PointLight {
    vec4 positionRange;
    vec4 colorIntensity;
};

layout(std140, binding = 3) uniform LightsBlock {
    PointLight pointLights[MAX_POINT_LIGHTS];
} lights;
