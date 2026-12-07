#version 450 core
#include "common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec4 vTangent;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D diffuseTex;
layout(binding = 1) uniform sampler2D normalTex;
layout(binding = 2) uniform sampler2D specularTex;
layout(binding = 3) uniform sampler2DShadow shadowMap;
layout(binding = 4) uniform sampler2D sceneColor;   // opaque objects, for glass refraction
layout(binding = 5) uniform sampler2D sceneDepth;
layout(binding = 6) uniform samplerCube prefiltered;   // see core/src/Ibl.h
layout(binding = 7) uniform sampler2D iblTable;

// Environment radiance around world direction `d`, filtered for mip `level`.
vec3 Environment(vec3 d, float level)
{
    return textureLod(prefiltered, vec3(d.xy, -d.z), level).rgb;   // cr::CubeFromWorld
}

// Split-sum image based lighting, for the path tracer's material (energy conserving, no occlusion).
vec3 ImageLighting(vec3 N, vec3 V, vec3 albedo, vec3 specColor, float shininess)
{
    vec3 total = material.diffuse.rgb + material.specular.rgb;
    float scale = 1.0 / max(max(total.r, max(total.g, total.b)), 1.0);
    float maxLevel = frame.ibl.y, tableSize = frame.ibl.z, maxExponent = frame.ibl.w;
    float level = clamp((maxExponent - log2(shininess)) * (maxLevel / maxExponent), 0.0, maxLevel);
    vec2 tableUv = vec2(clamp(dot(N, V), 0.0, 1.0),
                        (level / maxLevel * (tableSize - 1.0) + 0.5) / tableSize);
    vec3 specular = specColor * Environment(reflect(-V, N), level) * textureLod(iblTable, tableUv, 0.0).r;
    return (albedo * Environment(N, maxLevel) + specular) * scale;
}

// 3x3 PCF on the directional shadow map. Returns 1 = lit, 0 = in shadow.
float SunShadow(vec3 worldPos)
{
    if (frame.shadowParams.w == 0.0)
        return 1.0;
    vec4 clip = frame.sunViewProj * vec4(worldPos, 1.0);
    vec3 p = clip.xyz / clip.w * 0.5 + 0.5;   // GL clip space [-1,1] -> [0,1]
    if (p.z >= 1.0)
        return 1.0;
    float texel = frame.shadowParams.x;
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            sum += texture(shadowMap, vec3(p.xy + vec2(x, y) * texel, p.z));
    return sum / 9.0;
}

vec3 BlinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 specColor, float shininess)
{
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0)
        return vec3(0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), shininess);
    return (albedo * NdotL + specColor * spec * NdotL) * radiance;
}

// --- Glass (screen space): the opaque image and its depth are bound at slots 4 and 5. ---

vec2 ScreenUV(vec3 worldPos)
{
    vec4 clip = frame.viewProj * vec4(worldPos, 1.0);
    return clip.xy / clip.w * 0.5 + 0.5;   // texture row 0 = clip y -1 in every kernel
}

// Linear radiance of the opaque scene seen from `origin` along `dir`. The distance to it is taken
// from the opaque depth at `uv` (the surface straight behind); the ray end is then looked up.
vec3 SceneRadiance(vec3 origin, vec3 dir, vec2 uv)
{
    float depth = texture(sceneDepth, clamp(uv, 0.0, 1.0)).r;
    vec4 p = frame.invViewProj * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    float dist = max(length(p.xyz / p.w - origin), 0.05);
    vec4 clip = frame.viewProj * vec4(origin + dir * dist, 1.0);
    if (clip.w <= 0.0)   // behind the camera: nothing on screen
        return frame.ibl.x > 0.0 ? Environment(dir, 0.0) : frame.ambient.rgb;
    vec3 c = pow(texture(sceneColor, clip.xy / clip.w * 0.5 + 0.5).rgb, vec3(frame.display.x));
    return c / max(1.0 - c, vec3(1.0 / 255.0)) / frame.ambient.w;   // undo exposure and tone map of main()
}

void main()
{
    vec4 diffuseSample = texture(diffuseTex, vUV);
    float alpha = diffuseSample.a * material.diffuse.a;
    bool blended = material.params.z > 0.0;
    if (blended ? alpha <= 0.0 : alpha < 0.5)   // blended: drawn with alpha blending; else cut-out
        discard;
    vec3 albedo = material.diffuse.rgb * diffuseSample.rgb;
    vec3 specColor = material.specular.rgb * texture(specularTex, vUV).rgb;
    float shininess = max(material.specular.a, 1.0);

    // Normal mapping (a flat normal texture is bound when there is none).
    vec3 N = normalize(vNormal);
    vec3 T = normalize(vTangent.xyz - N * dot(N, vTangent.xyz));
    vec3 B = cross(N, T) * vTangent.w;
    vec3 tn = texture(normalTex, vUV).xyz * 2.0 - 1.0;
    N = normalize(mat3(T, B, N) * tn);
    if (!gl_FrontFacing)
        N = -N;

    vec3 V = normalize(frame.cameraPosition.xyz - vWorldPos);
    vec3 color = frame.ambient.rgb * albedo + material.emissive.rgb;
    if (frame.ibl.x > 0.0)   // the environment replaces the constant ambient term
        color = ImageLighting(N, V, albedo, specColor, shininess) + material.emissive.rgb;

    if (frame.sunColor.w > 0.0) {
        vec3 L = -normalize(frame.sunDirection.xyz);
        color += BlinnPhong(N, V, L, frame.sunColor.rgb, albedo, specColor, shininess) * SunShadow(vWorldPos);
    }

    int pointCount = int(frame.shadowParams.y);
    for (int i = 0; i < pointCount; ++i) {
        PointLight light = lights.pointLights[i];
        vec3 toLight = light.positionRange.xyz - vWorldPos;
        float dist = length(toLight);
        float range = light.positionRange.w;
        // Smooth window to zero at `range`, times inverse square falloff.
        float window = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
        float attenuation = window * window / (dist * dist + 1.0);
        color += BlinnPhong(N, V, toLight / dist, light.colorIntensity.rgb * attenuation, albedo, specColor, shininess);
    }

    // Glass: Fresnel mix of refraction and reflection, both looked up in the opaque image (screen space).
    float transmission = material.params.x;
    if (transmission > 0.0) {
        float ior = material.params.y;
        float f0 = (ior - 1.0) / (ior + 1.0);
        f0 *= f0;
        float fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);

        // Refraction through the object's bounding sphere: in at this point, out on the far side.
        vec3 center = object.boundingSphere.xyz;
        float radius = object.boundingSphere.w;
        vec3 dir = refract(-V, N, 1.0 / ior);
        vec3 exitPos = vWorldPos;
        vec3 oc = vWorldPos - center;
        float b = dot(oc, dir);
        float disc = b * b - (dot(oc, oc) - radius * radius);
        if (disc > 0.0) {
            exitPos = vWorldPos + dir * max(-b + sqrt(disc), 0.0);
            vec3 out_ = refract(dir, -normalize(exitPos - center), ior);
            if (dot(out_, out_) > 0.0) dir = out_;   // else total internal reflection: keep going straight
        }
        vec3 behind = SceneRadiance(exitPos, dir, ScreenUV(exitPos));

        vec3 R = reflect(-V, N);
        vec3 reflected = SceneRadiance(vWorldPos, R, ScreenUV(vWorldPos));

        vec3 glass = (1.0 - fresnel) * behind * material.diffuse.rgb + fresnel * reflected;
        // Highlights: the lights' mirror images (specular term only).
        if (frame.sunColor.w > 0.0)
            glass += BlinnPhong(N, V, -normalize(frame.sunDirection.xyz), frame.sunColor.rgb, vec3(0.0), specColor,
                                shininess) * fresnel;
        for (int i = 0; i < pointCount; ++i) {
            PointLight light = lights.pointLights[i];
            vec3 toLight = light.positionRange.xyz - vWorldPos;
            float dist = length(toLight);
            float window = clamp(1.0 - pow(dist / light.positionRange.w, 4.0), 0.0, 1.0);
            float attenuation = window * window / (dist * dist + 1.0);
            glass += BlinnPhong(N, V, toLight / dist, light.colorIntensity.rgb * attenuation, vec3(0.0), specColor,
                                shininess) * fresnel;
        }
        color = mix(color, glass, transmission);
    }

    // Reinhard tone map + gamma: the back buffer is not sRGB.
    color *= frame.ambient.w;   // exposure
    color = color / (1.0 + color);
    outColor = vec4(pow(color, vec3(frame.display.y)), blended ? alpha : 1.0);
}
