#version 450 core
#include "common.glsl"

// The holes of cut-out materials cast no shadow (the same test as forward.frag).
layout(location = 0) in vec2 vUV;

layout(binding = 0) uniform sampler2D baseColorTex;

void main()
{
    if (texture(baseColorTex, vUV).a * material.baseColor.a < 0.5)
        discard;
}
