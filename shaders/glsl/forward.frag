#version 450 core
#include "common.glsl"
#include "brdf.glsl"
#include "tonemap.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec4 vTangent;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D baseColorTex;
layout(binding = 1) uniform sampler2D normalTex;
layout(binding = 2) uniform sampler2D metallicRoughnessTex;   // G roughness, B metallic
layout(binding = 3) uniform sampler2DShadow shadowMap;
layout(binding = 4) uniform sampler2D sceneColor;   // opaque objects, for glass refraction
layout(binding = 5) uniform sampler2D sceneDepth;
layout(binding = 6) uniform samplerCube prefiltered;   // see core/src/Ibl.h
layout(binding = 7) uniform sampler2D dfgTex;
layout(binding = 8) uniform sampler2D occlusionTex;
layout(binding = 9) uniform sampler2D emissiveTex;

// Environment radiance around world direction `d`, filtered for mip `level`.
vec3 Environment(vec3 d, float level)
{
    return textureLod(prefiltered, vec3(d.xy, -d.z), level).rgb;   // cr::CubeFromWorld
}

// The table's first and last entries are at 0 and 1 (cr::SampleDfg).
vec2 Dfg(float NoV, float roughness)
{
    float size = frame.ibl.z;
    return textureLod(dfgTex, (vec2(NoV, roughness) * (size - 1.0) + 0.5) / size, 0.0).rg;
}

// Light of the surroundings: the environment (split sum), or the constant ambient as a uniform one.
vec3 AmbientLighting(Brdf brdf, vec3 N, vec3 V, float roughness)
{
    vec3 irradiance = frame.ambient.rgb;   // over pi
    vec3 radiance = frame.ambient.rgb;
    if (frame.ibl.x > 0.0) {
        irradiance = Environment(N, frame.ibl.w);
        // Rough surfaces reflect from nearer the normal than the mirror direction.
        vec3 R = normalize(mix(reflect(-V, N), N, brdf.alpha * brdf.alpha));
        radiance = Environment(R, roughness * frame.ibl.y);
    }
    return brdf.diffuseColor * irradiance + brdf.specularAlbedo * radiance;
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

// A light of `radiance` from direction L.
vec3 DirectLight(Brdf brdf, vec3 N, vec3 V, vec3 L, vec3 radiance)
{
    return BrdfEval(brdf, N, V, L) * radiance * max(dot(N, L), 0.0);
}

// Point light `i` as seen from this fragment.
vec3 PointRadiance(int i, out vec3 L)
{
    PointLight light = lights.pointLights[i];
    vec3 toLight = light.positionRange.xyz - vWorldPos;
    float dist = length(toLight);
    L = toLight / dist;
    // Smooth window to zero at `range`, times inverse square falloff.
    float window = clamp(1.0 - pow(dist / light.positionRange.w, 4.0), 0.0, 1.0);
    return light.colorIntensity.rgb * (window * window / (dist * dist + 1.0));
}

// --- Glass (screen space): the opaque image and its depth are bound at slots 4 and 5. ---

vec2 ScreenUV(vec3 worldPos)
{
    vec4 clip = frame.viewProj * vec4(worldPos, 1.0);
    return clip.xy / clip.w * 0.5 + 0.5;   // texture row 0 = clip y -1 in every kernel
}

// Linear radiance of the opaque scene seen from `origin` along `dir`. The distance to it is taken
// from the opaque depth at `uv` (the surface straight behind); the ray end is then looked up, in mip
// level `lod` of the image: rough glass blurs what is seen through it.
vec3 SceneRadiance(vec3 origin, vec3 dir, vec2 uv, float lod)
{
    float depth = texture(sceneDepth, clamp(uv, 0.0, 1.0)).r;
    vec4 p = frame.invViewProj * vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    float dist = max(length(p.xyz / p.w - origin), 0.05);
    vec4 clip = frame.viewProj * vec4(origin + dir * dist, 1.0);
    if (clip.w <= 0.0)   // behind the camera: nothing on screen
        return frame.ibl.x > 0.0 ? Environment(dir, 0.0) : frame.ambient.rgb;
    vec3 c = pow(textureLod(sceneColor, clip.xy / clip.w * 0.5 + 0.5, lod).rgb, vec3(frame.display.x));
    return InverseToneMap(c, int(frame.display.w)) / frame.ambient.w;   // undo exposure and tone map of main()
}

void main()
{
    vec4 baseSample = texture(baseColorTex, vUV);
    float alpha = baseSample.a * material.baseColor.a;
    bool blended = material.params.z > 0.0;
    if (blended ? alpha <= 0.0 : alpha < 0.5)   // blended: drawn with alpha blending; else cut-out
        discard;
    vec3 baseColor = material.baseColor.rgb * baseSample.rgb;
    vec4 metallicRoughness = texture(metallicRoughnessTex, vUV);
    float roughness = clamp(material.surface.y * metallicRoughness.g, kMIN_ROUGHNESS, 1.0);
    float metallic = material.surface.x * metallicRoughness.b;

    // Normal mapping (a flat normal texture is bound when there is none).
    vec3 N = normalize(vNormal);
    vec3 T = normalize(vTangent.xyz - N * dot(N, vTangent.xyz));
    vec3 B = cross(N, T) * vTangent.w;
    vec3 tn = texture(normalTex, vUV).xyz * 2.0 - 1.0;
    N = normalize(mat3(T, B, N) * tn);
    if (!gl_FrontFacing)
        N = -N;

    // Debug views (cr/DebugView.h): one kind of data, unlit, raw (no exposure, tone map or gamma), opaque.
    int debugView = int(frame.display.z + 0.5);
    if (debugView != 0) {
        vec3 value = vec3(0.0);
        if (debugView == 1)
            value = baseColor;
        else if (debugView == 2)
            value = N * 0.5 + 0.5;
        else if (debugView == 3)
            value = vec3(roughness);
        else if (debugView == 4)
            value = vec3(metallic);
        else if (debugView == 5)
            value = vec3(material.emissive.a * texture(occlusionTex, vUV).r);
        else if (debugView == 6)
            value = material.emissive.rgb * texture(emissiveTex, vUV).rgb;
        else
            value = vec3(alpha);
        outColor = vec4(value, 1.0);
        return;
    }

    vec3 V = normalize(frame.cameraPosition.xyz - vWorldPos);
    float NoV = clamp(dot(N, V), 1e-4, 1.0);
    Brdf brdf = MakeBrdf(baseColor, metallic, roughness, material.surface.z, Dfg(NoV, roughness));
    float occlusion = material.emissive.a * texture(occlusionTex, vUV).r;
    vec3 emissive = material.emissive.rgb * texture(emissiveTex, vUV).rgb;
    vec3 color = AmbientLighting(brdf, N, V, roughness) * occlusion + emissive;

    if (frame.sunColor.w > 0.0) {
        vec3 L = -normalize(frame.sunDirection.xyz);
        color += DirectLight(brdf, N, V, L, frame.sunColor.rgb) * SunShadow(vWorldPos);
    }

    int pointCount = int(frame.shadowParams.y);
    for (int i = 0; i < pointCount; ++i) {
        vec3 L;
        vec3 radiance = PointRadiance(i, L);
        color += DirectLight(brdf, N, V, L, radiance);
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

        // Roughness blurs the lookups: the mip level grows with it (Filament's rule, scaled down for low
        // IORs, which bend little). Smooth glass reads level 0, as before.
        float glassRoughness = clamp(material.surface.y * metallicRoughness.g, kMIN_ROUGHNESS, 1.0);
        ivec2 sceneSize = textureSize(sceneColor, 0);
        float maxLod = log2(float(max(sceneSize.x, sceneSize.y)));
        float lod = (glassRoughness - kMIN_ROUGHNESS) / (1.0 - kMIN_ROUGHNESS) * clamp(ior * 2.0 - 2.0, 0.0, 1.0) * maxLod;

        vec3 behind = SceneRadiance(exitPos, dir, ScreenUV(exitPos), lod);

        vec3 R = reflect(-V, N);
        vec3 reflected = SceneRadiance(vWorldPos, R, ScreenUV(vWorldPos), lod);

        vec3 glass = (1.0 - fresnel) * behind * material.baseColor.rgb + fresnel * reflected;
        // Highlights: the lights' mirror images, widened by the roughness.
        Brdf coat = Brdf(vec3(0.0), vec3(f0), 1.0, RoughnessToAlpha(glassRoughness), vec3(1.0), vec3(0.0));
        if (frame.sunColor.w > 0.0)
            glass += DirectLight(coat, N, V, -normalize(frame.sunDirection.xyz), frame.sunColor.rgb);
        for (int i = 0; i < pointCount; ++i) {
            vec3 L;
            vec3 radiance = PointRadiance(i, L);
            glass += DirectLight(coat, N, V, L, radiance);
        }
        color = mix(color, glass, transmission);
    }

    // Tone map (cr::ToneMapper) + gamma: the back buffer is not sRGB.
    color *= frame.ambient.w;   // exposure
    color = ToneMap(color, int(frame.display.w));
    outColor = vec4(pow(color, vec3(frame.display.y)), blended ? alpha : 1.0);
}
