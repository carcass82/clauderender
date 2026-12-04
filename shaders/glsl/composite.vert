#version 450 core
// Fullscreen triangle: copies the offscreen opaque image to the back buffer (ForwardRenderer glass path).

layout(location = 0) in vec3 inPosition;   // (-1,-1) (3,-1) (-1,3)
layout(location = 0) out vec2 vUV;

void main()
{
    vUV = inPosition.xy * 0.5 + 0.5;   // texture row 0 = clip y -1 in every kernel
    gl_Position = vec4(inPosition.xy, 0.0, 1.0);
}
