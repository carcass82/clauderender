#version 450 core
// On-screen UI: vertex colour times the font atlas (white outside glyphs' alpha).

layout(location = 0) in vec2 vUV;
layout(location = 1) in vec4 vColor;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D atlas;

void main()
{
    outColor = vColor * texture(atlas, vUV);
}
