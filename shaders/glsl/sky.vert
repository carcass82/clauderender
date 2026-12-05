#version 450 core
// Fullscreen triangle for the sky.

layout(location = 0) in vec3 aPosition;
layout(location = 0) out vec2 vNdc;

void main()
{
    vNdc = aPosition.xy;
    gl_Position = vec4(aPosition.xy, 0.0, 1.0);
}
