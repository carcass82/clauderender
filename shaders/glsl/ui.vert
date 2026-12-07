#version 450 core
// On-screen UI (core/src/ui/UiDraw.cpp): pixel coordinates to clip space.

layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 inUV;
layout(location = 2) in vec4 inColor;
layout(location = 0) out vec2 vUV;
layout(location = 1) out vec4 vColor;

layout(std140, binding = 0) uniform UiBlock {
    vec4 transform;   // xy = scale, zw = offset
} ui;

void main()
{
    vUV = inUV;
    vColor = inColor;
    gl_Position = vec4(inPosition * ui.transform.xy + ui.transform.zw, 0.0, 1.0);
}
