#version 450 core
// The environment cube map behind the scene, exposed and tone mapped like forward.frag.
#include "common.glsl"
#include "tonemap.glsl"

layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform samplerCube environment;

void main()
{
    vec4 p = frame.invViewProj * vec4(vNdc, 0.0, 1.0);
    // Cube maps are left-handed: Z is negated at lookup (cr::CubeFromWorld).
    vec3 direction = p.xyz / p.w - frame.cameraPosition.xyz;
    vec3 color = textureLod(environment, vec3(direction.xy, -direction.z), 0.0).rgb * frame.ambient.w;
    color = ToneMap(color, int(frame.display.w));
    outColor = vec4(pow(color, vec3(frame.display.y)), 1.0);
}
