// The material model of core/include/cr/Brdf.h, for forward.frag and pathtrace.rgen: keep both and the
// copy in shaders/hlsl/pathtrace.hlsl in step. The DFG value is looked up by the caller.

const float kMIN_ROUGHNESS = 0.045;
const float kINV_PI = 0.31830988618;

float RoughnessToAlpha(float roughness)
{
    float r = clamp(roughness, kMIN_ROUGHNESS, 1.0);
    return r * r;
}

// GGX distribution of microfacet normals.
float GgxD(float NoH, float alpha)
{
    float a = NoH * alpha;
    float k = alpha / (1.0 - NoH * NoH + a * a);
    return k * k * kINV_PI;
}

// Height-correlated Smith visibility: G2 / (4 N.V N.L).
float SmithGgxVisibility(float NoV, float NoL, float alpha)
{
    float a2 = alpha * alpha;
    float lambdaV = NoL * sqrt((NoV - a2 * NoV) * NoV + a2);
    float lambdaL = NoV * sqrt((NoL - a2 * NoL) * NoL + a2);
    return 0.5 / (lambdaV + lambdaL);
}

// Smith masking of one direction.
float SmithGgxG1(float NoV, float alpha)
{
    float a2 = alpha * alpha;
    return 2.0 * NoV / (NoV + sqrt(a2 + (1.0 - a2) * NoV * NoV));
}

float SchlickWeight(float cosTheta)
{
    float m = clamp(1.0 - cosTheta, 0.0, 1.0);
    return m * m * m * m * m;
}

// A microfacet normal visible from v, both in a frame with the surface normal along +Z.
vec3 SampleGgxVisibleNormal(vec3 v, float alpha, vec2 u)
{
    v = normalize(vec3(v.x * alpha, v.y * alpha, v.z));
    float phi = 6.28318530718 * u.x;
    float z = (1.0 - u.y) * (1.0 + v.z) - v.z;
    float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    vec3 h = vec3(sinTheta * cos(phi), sinTheta * sin(phi), z) + v;
    return normalize(vec3(h.x * alpha, h.y * alpha, h.z));
}

// Density over directions of reflecting V about such a normal.
float GgxReflectionPdf(float NoV, float NoH, float alpha)
{
    if (NoH <= 0.0)
        return 0.0;
    float a2 = alpha * alpha;
    return GgxD(NoH, alpha) / (2.0 * (NoV + sqrt(a2 + (1.0 - a2) * NoV * NoV)));
}

// A material at a surface point seen from one direction.
struct Brdf {
    vec3 diffuseColor;
    vec3 f0;                  // specular reflectance seen head on
    float f90;                // and at grazing angles
    float alpha;
    vec3 energyCompensation;  // scales the specular lobe
    vec3 specularAlbedo;      // how much that lobe reflects of uniform light
};

// dfg: the table at (N.V, clamp(roughness, kMIN_ROUGHNESS, 1)).
Brdf MakeBrdf(vec3 baseColor, float metallic, float roughness, float reflectance, vec2 dfg)
{
    Brdf b;
    b.diffuseColor = baseColor * (1.0 - metallic);
    b.f0 = vec3(0.16 * reflectance * reflectance * (1.0 - metallic)) + baseColor * metallic;
    b.f90 = clamp(dot(b.f0, vec3(50.0 * 0.33)), 0.0, 1.0);
    b.alpha = RoughnessToAlpha(roughness);
    b.energyCompensation = vec3(1.0) + b.f0 * (1.0 / dfg.y - 1.0);
    b.specularAlbedo = (b.f0 * (dfg.y - dfg.x) + vec3(b.f90 * dfg.x)) * b.energyCompensation;
    return b;
}

// The BRDF value (without the cosine) for light from L seen from V; 0 for light from below. N.V is
// clamped: smooth shading can turn a visible point's normal slightly away from the viewer.
vec3 BrdfEval(Brdf brdf, vec3 N, vec3 V, vec3 L)
{
    float NoV = clamp(dot(N, V), 1e-4, 1.0);
    float NoL = dot(N, L);
    if (NoL <= 0.0)
        return vec3(0.0);
    vec3 H = normalize(V + L);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float VoH = clamp(dot(V, H), 0.0, 1.0);
    vec3 F = brdf.f0 + (vec3(brdf.f90) - brdf.f0) * SchlickWeight(VoH);
    vec3 specular = F * (GgxD(NoH, brdf.alpha) * SmithGgxVisibility(NoV, NoL, brdf.alpha));
    return brdf.diffuseColor * kINV_PI + specular * brdf.energyCompensation;
}
