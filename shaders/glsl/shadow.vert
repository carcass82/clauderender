#version 450 core
#include "common.glsl"

layout(location = 0) in vec3 inPosition;

void main()
{
    gl_Position = frame.sunViewProj * object.model * vec4(inPosition, 1.0);
}
