#version 450 core
// Colour and depth of the opaque pass, so translucent objects can be drawn over it (depth tested).

layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D sceneColor;
layout(binding = 1) uniform sampler2D sceneDepth;

void main()
{
    outColor = vec4(texture(sceneColor, vUV).rgb, 1.0);
    gl_FragDepth = texture(sceneDepth, vUV).r;
}
