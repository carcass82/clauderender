#version 450 core
#include "common.glsl"

// shadow.vert for cut-out materials: the fragment shader needs the texture coordinates.
layout(location = 0) in vec3 inPosition;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec2 vUV;

void main()
{
    vUV = inUV;
    gl_Position = frame.sunViewProj * object.model * vec4(inPosition, 1.0);
}
