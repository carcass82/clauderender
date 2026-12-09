// The path tracing integrator of the `dx12pt` kernel (DXR, shader model 6.3): an HLSL port of
// shaders/glsl/pathtrace.rgen, itself a port of core/include/cr/PathTracing.h and the samplers in
// cr/Random.h used by `swpt` and `cudapt`. Keep the three in step: same random numbers, same order of
// operations. The structs match Dx12PathTracer.cpp.

struct Triangle { float3 n0, n1, n2; float2 uv0, uv1, uv2; float3 geometricNormal; int material; float4 t0, t1, t2; };
struct Edges { float3 v0, edge1, edge2; uint id; };
struct Material
{
    float3 baseColor, emissive;
    float metallic, roughness, reflectance, opacity;
    int blend;
    float transmission, ior;
    int baseColorTexture, metallicRoughnessTexture, emissiveTexture, normalTexture;
    float ambientOcclusion;
    int occlusionTexture;
};
struct Light { int type; float3 color; float intensity; float3 position; float3 direction; float range; int castShadows; };
struct Image { int width, height; uint offset; };

RaytracingAccelerationStructure topLevel : register(t0);
StructuredBuffer<Triangle> triangles : register(t1);
StructuredBuffer<Edges> edges : register(t2);
StructuredBuffer<Material> materials : register(t3);
StructuredBuffer<Light> lights : register(t4);
StructuredBuffer<Image> images : register(t5);
StructuredBuffer<uint> texels : register(t6);
StructuredBuffer<float> srgbToLinear : register(t7);
StructuredBuffer<float3> environment : register(t8);   // cube faces
StructuredBuffer<float> environmentCdf : register(t9);
StructuredBuffer<float2> dfgTable : register(t10);     // cr/Brdf.h
RWStructuredBuffer<float3> accum : register(u0);
RWStructuredBuffer<uint> pixels : register(u1);

cbuffer Push : register(b0)
{
    float3 position; int width;
    float3 forward; int height;
    float3 right; uint sampleIndex;
    float3 up; uint lightCount;
    float3 background; float epsilon;
    int hasTranslucent; int environmentSize; float exposure; int environmentRes;
    float invGamma; int debugView;   // cr::DebugView, 0 = lit
    int toneMapper;                  // cr::ToneMapper
    uint samples;                    // samples per pixel in this dispatch, >= 1
};

struct Payload { int hitTriangle; };

static const float kMIN_ROUGHNESS = 0.045;
static const int kDFG_SIZE = 64;
static const int kMaxBounces = 64;
static const int kRouletteStart = 3;
static const float kInfinity = asfloat(0x7f800000u);
static const float kOneOverPi = 0.318309886183790671538;
static const float kOneOverTwoPi = 0.159154943091895335769;
static const float kTwoPi = 6.28318530717958647693;

struct Ray { float3 origin; float3 direction; float tMax; };
struct Hit { float t, u, v; int primitive; };

Ray MakeRay(float3 origin, float3 direction, float tMax)
{
    Ray r;
    r.origin = origin;
    r.direction = direction;
    r.tMax = tMax;
    return r;
}

// --- PCG32 ---
static uint64_t rngState, rngInc;

uint NextUInt()
{
    uint64_t old = rngState;
    rngState = old * ((uint64_t(0x5851F42Du) << 32) | uint64_t(0x4C957F2Du)) + rngInc; // 6364136223846793005
    uint xorShifted = uint(((old >> 18) ^ old) >> 27);
    uint rot = uint(old >> 59);
    return (xorShifted >> rot) | (xorShifted << ((32u - rot) & 31u));
}

void SeedRng(uint64_t seed, uint64_t sequence)
{
    rngState = 0;
    rngInc = (sequence << 1) | 1;
    NextUInt();
    rngState += seed;
    NextUInt();
}

float NextFloat() { return float(NextUInt() >> 8) * (1.0 / 16777216.0); }

float2 NextFloat2()
{
    float x = NextFloat();   // separate statements: the order of the two draws matters
    float y = NextFloat();
    return float2(x, y);
}

// --- Sampling ---
void BuildOrthonormalBasis(float3 n, out float3 t, out float3 b)
{
    float s = (asuint(n.z) & 0x80000000u) != 0u ? -1.0 : 1.0;
    precise float a = -1.0 / (s + n.z);
    precise float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

float3 SampleCosineHemisphere(float2 u)
{
    float r = sqrt(u.x);
    float phi = kTwoPi * u.y;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u.x)));
}

// pow(0, y) is undefined; C++ gives 0 for y > 0.
float Pow(float x, float y) { return x > 0.0 ? pow(x, y) : 0.0; }

// --- Tracing ---
bool Trace(Ray ray, out Hit hit)
{
    hit = (Hit)0;
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.TMin = 0.0;
    desc.Direction = ray.direction;
    desc.TMax = ray.tMax;
    Payload payload;
    payload.hitTriangle = -1;
    TraceRay(topLevel, RAY_FLAG_FORCE_OPAQUE, 0xff, 0, 0, 0, desc, payload);
    if (payload.hitTriangle < 0) return false;
    // Moller-Trumbore, as in cr::TraverseBvh.
    Edges tri = edges[payload.hitTriangle];
    precise float3 p = cross(ray.direction, tri.edge2);
    precise float invDet = 1.0 / dot(tri.edge1, p);
    precise float3 s = ray.origin - tri.v0;
    precise float u = dot(s, p) * invDet;
    precise float3 q = cross(s, tri.edge1);
    precise float v = dot(ray.direction, q) * invDet;
    precise float t = dot(tri.edge2, q) * invDet;
    hit.t = t;
    hit.u = u;
    hit.v = v;
    hit.primitive = payload.hitTriangle;
    return true;
}

bool Occluded(Ray ray)
{
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.TMin = 0.0;
    desc.Direction = ray.direction;
    desc.TMax = ray.tMax;
    Payload payload;
    payload.hitTriangle = 0;   // stays unless the miss shader runs
    TraceRay(topLevel,
             RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
             0xff, 0, 0, 0, desc, payload);
    return payload.hitTriangle >= 0;
}

// --- Environment: port of cr/CubeMap.h ---
void CubeFromDirection(float3 d, out int face, out float s, out float t)
{
    float ax = abs(d.x), ay = abs(d.y), az = abs(d.z);
    float sc, tc, ma;
    if (az >= ax && az >= ay) {
        face = d.z < 0.0 ? 5 : 4;
        sc = d.z < 0.0 ? -d.x : d.x;
        tc = -d.y;
        ma = az;
    } else if (ay >= ax) {
        face = d.y < 0.0 ? 3 : 2;
        sc = d.x;
        tc = d.y < 0.0 ? -d.z : d.z;
        ma = ay;
    } else {
        face = d.x < 0.0 ? 1 : 0;
        sc = d.x < 0.0 ? d.z : -d.z;
        tc = -d.y;
        ma = ax;
    }
    precise float u = 0.5 * (sc / ma + 1.0), v = 0.5 * (tc / ma + 1.0);
    s = u;
    t = v;
}

float3 CubeDirection(int face, float s, float t)
{
    float sc = 2.0 * s - 1.0, tc = 2.0 * t - 1.0;
    if (face == 0) return float3(1.0, -tc, -sc);
    if (face == 1) return float3(-1.0, -tc, sc);
    if (face == 2) return float3(sc, 1.0, tc);
    if (face == 3) return float3(sc, -1.0, -tc);
    if (face == 4) return float3(sc, -tc, 1.0);
    return float3(-sc, -tc, -1.0);
}

float3 CubeTexel(int face, int ix, int iy)
{
    int size = environmentSize;
    if (ix < 0 || iy < 0 || ix >= size || iy >= size) { // seamless: from the neighbouring face
        float s, t;
        float3 d = CubeDirection(face, (float(ix) + 0.5) / float(size), (float(iy) + 0.5) / float(size));
        CubeFromDirection(d, face, s, t);
        ix = clamp(int(s * float(size)), 0, size - 1);
        iy = clamp(int(t * float(size)), 0, size - 1);
    }
    return environment[(face * size + iy) * size + ix];
}

float3 Sky(float3 direction)
{
    if (environmentSize == 0) return background;
    int face;
    float s, t;
    CubeFromDirection(float3(direction.xy, -direction.z), face, s, t); // cr::CubeFromWorld
    precise float x = s * float(environmentSize) - 0.5, y = t * float(environmentSize) - 0.5;
    float fx = floor(x), fy = floor(y);
    float tx = x - fx, ty = y - fy;
    int ix = int(fx), iy = int(fy);
    precise float3 top = CubeTexel(face, ix, iy) * (1.0 - tx) + CubeTexel(face, ix + 1, iy) * tx;
    precise float3 bottom = CubeTexel(face, ix, iy + 1) * (1.0 - tx) + CubeTexel(face, ix + 1, iy + 1) * tx;
    precise float3 result = top * (1.0 - ty) + bottom * ty;
    return result;
}

// --- Environment sampling: port of cr/EnvironmentSampling.h ---
float EnvironmentCellPdf(int face, float s, float t)
{
    int res = environmentRes;
    int x = clamp(int(s * float(res)), 0, res - 1), y = clamp(int(t * float(res)), 0, res - 1);
    int cell = (face * res + y) * res + x;
    // Root descriptors are not bounds checked: no index -1.
    float previous = cell > 0 ? environmentCdf[max(cell - 1, 0)] : 0.0;
    float p = environmentCdf[cell] - previous;
    precise float sc = 2.0 * s - 1.0, tc = 2.0 * t - 1.0;
    precise float r2 = 1.0 + sc * sc + tc * tc;
    precise float pdf = p * r2 * sqrt(r2) * float(res) * float(res) * 0.25;
    return pdf;
}

float EnvironmentPdf(float3 direction)
{
    int face;
    float s, t;
    CubeFromDirection(float3(direction.xy, -direction.z), face, s, t);
    return EnvironmentCellPdf(face, s, t);
}

float3 SampleEnvironment(float u0, float u1, float u2, out float pdf)
{
    int res = environmentRes;
    int low = 0, high = 6 * res * res - 1;
    while (low < high) {
        int mid = (low + high) / 2;
        if (environmentCdf[mid] > u0) high = mid;
        else low = mid + 1;
    }
    int face = low / (res * res);
    precise float s = (float(low % res) + u1) / float(res);
    precise float t = (float(low / res % res) + u2) / float(res);
    pdf = EnvironmentCellPdf(face, s, t);
    float3 d = normalize(CubeDirection(face, s, t));
    return float3(d.xy, -d.z);
}

float MisWeight(float a, float b)
{
    float r = b / a;
    return 1.0 / (1.0 + r * r);
}

// --- Materials ---
float MaxComponent(float3 c) { return max(c.x, max(c.y, c.z)); }

float PointAttenuation(float dist, float range)
{
    float window = clamp(1.0 - Pow(dist / range, 4.0), 0.0, 1.0);
    return window * window / (dist * dist + 1.0);
}

float4 Texel(Image image, int ix, int iy, bool srgb)
{
    // Wrap around, also for negative coordinates.
    ix = ix >= 0 ? ix % image.width : image.width - 1 - (-(ix + 1)) % image.width;
    iy = iy >= 0 ? iy % image.height : image.height - 1 - (-(iy + 1)) % image.height;
    uint p = texels[image.offset + uint(iy) * uint(image.width) + uint(ix)];
    if (!srgb)
        return float4(float(p & 255u), float((p >> 8) & 255u), float((p >> 16) & 255u), float(p >> 24)) / 255.0;
    return float4(srgbToLinear[p & 255u], srgbToLinear[(p >> 8) & 255u], srgbToLinear[(p >> 16) & 255u],
                  float(p >> 24) / 255.0);
}

float4 SampleTexture(int index, float2 uv, bool srgb)
{
    Image image = images[index];
    precise float x = uv.x * float(image.width) - 0.5, y = uv.y * float(image.height) - 0.5;
    float fx = floor(x), fy = floor(y);
    float tx = x - fx, ty = y - fy;
    int ix = int(fx), iy = int(fy);
    precise float4 top = Texel(image, ix, iy, srgb) * (1.0 - tx) + Texel(image, ix + 1, iy, srgb) * tx;
    precise float4 bottom = Texel(image, ix, iy + 1, srgb) * (1.0 - tx) + Texel(image, ix + 1, iy + 1, srgb) * tx;
    precise float4 result = top * (1.0 - ty) + bottom * ty;
    return result;
}

// The normal of a normal map around the vertex normal n, in the frame forward.frag builds.
float3 MapNormal(int map, float2 uv, float3 n, float4 tangent)
{
    float3 t = tangent.xyz - n * dot(n, tangent.xyz);
    if (dot(t, t) <= 1e-12) return n;
    t = normalize(t);
    float3 b = cross(n, t) * tangent.w;
    float3 tn = SampleTexture(map, uv, false).xyz * 2.0 - 1.0;
    return normalize(t * tn.x + b * tn.y + n * tn.z);
}

// --- The material model: port of cr/Brdf.h ---
float RoughnessToAlpha(float roughness)
{
    float r = clamp(roughness, kMIN_ROUGHNESS, 1.0);
    return r * r;
}

float GgxD(float NoH, float alpha)
{
    float a = NoH * alpha;
    float k = alpha / (1.0 - NoH * NoH + a * a);
    return k * k * kOneOverPi;
}

float SmithGgxVisibility(float NoV, float NoL, float alpha)
{
    float a2 = alpha * alpha;
    float lambdaV = NoL * sqrt((NoV - a2 * NoV) * NoV + a2);
    float lambdaL = NoV * sqrt((NoL - a2 * NoL) * NoL + a2);
    return 0.5 / (lambdaV + lambdaL);
}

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

float3 SampleGgxVisibleNormal(float3 v, float alpha, float2 u)
{
    v = normalize(float3(v.x * alpha, v.y * alpha, v.z));
    float phi = kTwoPi * u.x;
    float z = (1.0 - u.y) * (1.0 + v.z) - v.z;
    float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    float3 h = float3(sinTheta * cos(phi), sinTheta * sin(phi), z) + v;
    return normalize(float3(h.x * alpha, h.y * alpha, h.z));
}

float GgxReflectionPdf(float NoV, float NoH, float alpha)
{
    if (NoH <= 0.0) return 0.0;
    float a2 = alpha * alpha;
    return GgxD(NoH, alpha) / (2.0 * (NoV + sqrt(a2 + (1.0 - a2) * NoV * NoV)));
}

struct Brdf
{
    float3 diffuseColor;
    float3 f0;
    float f90;
    float alpha;
    float3 energyCompensation;
    float3 specularAlbedo;
};

float2 SampleDfg(float NoV, float roughness)
{
    float x = clamp(NoV, 0.0, 1.0) * float(kDFG_SIZE - 1);
    float y = clamp(roughness, 0.0, 1.0) * float(kDFG_SIZE - 1);
    int x0 = int(x), y0 = int(y);
    int x1 = min(x0 + 1, kDFG_SIZE - 1), y1 = min(y0 + 1, kDFG_SIZE - 1);
    float tx = x - float(x0), ty = y - float(y0);
    float2 low = dfgTable[y0 * kDFG_SIZE + x0] * (1.0 - tx) + dfgTable[y0 * kDFG_SIZE + x1] * tx;
    float2 high = dfgTable[y1 * kDFG_SIZE + x0] * (1.0 - tx) + dfgTable[y1 * kDFG_SIZE + x1] * tx;
    return low * (1.0 - ty) + high * ty;
}

Brdf MakeBrdf(float3 baseColor, float metallic, float roughness, float reflectance, float NoV)
{
    Brdf b;
    b.diffuseColor = baseColor * (1.0 - metallic);
    b.f0 = (0.16 * reflectance * reflectance * (1.0 - metallic)).xxx + baseColor * metallic;
    b.f90 = clamp(dot(b.f0, (50.0 * 0.33).xxx), 0.0, 1.0);
    b.alpha = RoughnessToAlpha(roughness);
    float2 dfg = SampleDfg(NoV, clamp(roughness, kMIN_ROUGHNESS, 1.0));
    b.energyCompensation = (1.0).xxx + b.f0 * (1.0 / dfg.y - 1.0);
    b.specularAlbedo = (b.f0 * (dfg.y - dfg.x) + (b.f90 * dfg.x).xxx) * b.energyCompensation;
    return b;
}

float3 BrdfEval(Brdf brdf, float3 n, float3 v, float3 l)
{
    float NoV = clamp(dot(n, v), 1e-4, 1.0);
    float NoL = dot(n, l);
    if (NoL <= 0.0) return (0.0).xxx;
    float3 h = normalize(v + l);
    float NoH = clamp(dot(n, h), 0.0, 1.0);
    float VoH = clamp(dot(v, h), 0.0, 1.0);
    float3 F = brdf.f0 + (brdf.f90.xxx - brdf.f0) * SchlickWeight(VoH);
    float3 specular = F * (GgxD(NoH, brdf.alpha) * SmithGgxVisibility(NoV, NoL, brdf.alpha));
    return brdf.diffuseColor * kOneOverPi + specular * brdf.energyCompensation;
}

float Luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

float SpecularProbability(Brdf brdf)
{
    float specular = Luminance(brdf.specularAlbedo);
    float diffuse = Luminance(brdf.diffuseColor);
    if (specular <= 0.0 || diffuse <= 0.0) return specular > 0.0 ? 1.0 : 0.0;
    return clamp(specular / (specular + diffuse), 0.1, 0.9);
}

float Pdf(Brdf brdf, float specularProbability, float3 n, float3 wo, float3 wi)
{
    float pdf = (1.0 - specularProbability) * (max(dot(n, wi), 0.0) * kOneOverPi);
    if (specularProbability > 0.0) {
        float NoH = min(dot(n, normalize(wo + wi)), 1.0);
        pdf += specularProbability * GgxReflectionPdf(min(dot(n, wo), 1.0), NoH, brdf.alpha);
    }
    return pdf;
}

float2 HitUv(Triangle tri, Hit hit)
{
    float w = 1.0 - hit.u - hit.v;
    return tri.uv0 * w + tri.uv1 * hit.u + tri.uv2 * hit.v;
}

float Alpha(Material mat, float2 uv)
{
    if (mat.baseColorTexture >= 0) return mat.opacity * SampleTexture(mat.baseColorTexture, uv, true).a;
    return mat.opacity;
}

float ShadowVisibility(Ray ray)
{
    float visibility = 1.0;
    for (int i = 0; i < 16 && visibility > 0.0; ++i) {
        Hit hit;
        if (!Trace(ray, hit)) return visibility;
        Triangle tri = triangles[hit.primitive];
        Material mat = materials[tri.material];
        float alpha = Alpha(mat, HitUv(tri, hit));
        if (mat.blend != 0 ? mat.transmission > 0.0 : alpha >= 0.5) return 0.0;
        if (mat.blend != 0) visibility *= 1.0 - clamp(alpha, 0.0, 1.0);
        ray.origin += ray.direction * (hit.t + epsilon);
        ray.tMax -= hit.t + epsilon;
        if (ray.tMax <= 0.0) return visibility;
    }
    return 0.0;
}

bool SampleDielectric(Material mat, bool entering, float3 n, float3 ng, float3 wo, float u, out float3 wi, out bool refracted)
{
    float eta = entering ? 1.0 / mat.ior : mat.ior;
    float cosI = min(dot(n, wo), 1.0);
    float sin2T = eta * eta * (1.0 - cosI * cosI);
    float fresnel = 1.0;
    float cosT = 0.0;
    if (sin2T < 1.0) {
        cosT = sqrt(1.0 - sin2T);
        float rs = (eta * cosI - cosT) / (eta * cosI + cosT);
        float rp = (cosI - eta * cosT) / (cosI + eta * cosT);
        fresnel = 0.5 * (rs * rs + rp * rp);
    }
    refracted = u >= fresnel;
    wi = refracted ? normalize(-wo * eta + n * (eta * cosI - cosT)) : reflect(-wo, n);
    float side = dot(ng, wi);
    return refracted ? side < 0.0 : side > 0.0;
}

// Rough dielectric: SampleDielectric on a visible GGX normal (see PtSampleRoughDielectric in PathTracing.h).
bool SampleRoughDielectric(Material mat, bool entering, float3 n, float3 ng, float3 wo, float alpha, float u, float2 u2,
                           out float3 wi, out bool refracted, out float weight)
{
    float3 t, b;
    BuildOrthonormalBasis(n, t, b);
    float3 v = float3(dot(wo, t), dot(wo, b), dot(wo, n));
    float3 h = SampleGgxVisibleNormal(v, alpha, u2);
    float3 m = normalize(t * h.x + b * h.y + n * h.z);
    weight = 0.0;
    wi = float3(0.0, 0.0, 0.0);
    refracted = false;
    if (dot(m, wo) <= 0.0 || !SampleDielectric(mat, entering, m, ng, wo, u, wi, refracted)) return false;
    weight = SmithGgxG1(abs(dot(n, wi)), alpha);
    return weight > 0.0;
}

// --- Integrator ---
float3 TracePath(Ray ray)
{
    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 throughput = float3(1.0, 1.0, 1.0);
    float bsdfPdf = 0.0; // 0: an escape counts fully (camera ray, glass)

    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit hit;
        if (!Trace(ray, hit)) {
            float3 sky = Sky(ray.direction);
            if (environmentRes > 0 && bsdfPdf > 0.0) sky *= MisWeight(bsdfPdf, EnvironmentPdf(ray.direction));
            radiance += throughput * sky;
            break;
        }

        Triangle tri = triangles[hit.primitive];
        Material mat = materials[tri.material];
        precise float3 hitPosition = ray.origin + ray.direction * hit.t;
        float w = 1.0 - hit.u - hit.v;
        float2 uv = HitUv(tri, hit);
        float3 baseColor = mat.baseColor;
        float alpha = mat.opacity;
        if (mat.baseColorTexture >= 0) {
            float4 texel = SampleTexture(mat.baseColorTexture, uv, true);
            baseColor *= texel.rgb;
            alpha *= texel.a;
        }

        // The random draw happens only for blended surfaces, as in C++.
        bool passThrough = false;
        if (mat.blend != 0) passThrough = NextFloat() >= alpha;
        else passThrough = alpha < 0.5;
        if (passThrough) {
            ray.origin = hitPosition + ray.direction * epsilon;
            ray.tMax = kInfinity;
            continue;
        }

        float3 emissive = mat.emissive;
        if (mat.emissiveTexture >= 0) emissive *= SampleTexture(mat.emissiveTexture, uv, true).rgb;
        radiance += throughput * emissive;

        float3 wo = -ray.direction;
        float3 ng = tri.geometricNormal;
        float3 n = normalize(tri.n0 * w + tri.n1 * hit.u + tri.n2 * hit.v);
        if (dot(ng, wo) < 0.0) ng = -ng;
        bool backFace = dot(n, ng) < 0.0;
        float3 mapped = n;
        if (mat.normalTexture >= 0)
            mapped = MapNormal(mat.normalTexture, uv, n, tri.t0 * w + tri.t1 * hit.u + tri.t2 * hit.v);
        if (backFace) {
            n = -n;
            mapped = -mapped;
        }
        if (mat.normalTexture >= 0 && dot(mapped, wo) > 0.0) n = mapped; // else keep the vertex normal
        precise float3 origin = hitPosition + ng * epsilon;

        float metallic = mat.metallic;
        float roughness = mat.roughness;
        if (mat.metallicRoughnessTexture >= 0) {
            float4 texel = SampleTexture(mat.metallicRoughnessTexture, uv, false);
            roughness *= texel.g;
            metallic *= texel.b;
        }

        bool glass = false;
        if (mat.transmission > 0.0) glass = mat.transmission >= 1.0 || NextFloat() < mat.transmission;
        if (glass) {
            bool entering = dot(tri.geometricNormal, ray.direction) < 0.0;
            float3 wi;
            bool refracted = false;
            float choice = NextFloat();
            if (roughness > kMIN_ROUGHNESS) {
                float2 microfacet = NextFloat2();
                float weight = 0.0;
                if (!SampleRoughDielectric(mat, entering, n, ng, wo, RoughnessToAlpha(roughness), choice, microfacet, wi, refracted, weight)) break;
                throughput *= weight;
            } else if (!SampleDielectric(mat, entering, n, ng, wo, choice, wi, refracted)) break;
            if (refracted) {
                throughput *= mat.baseColor;
                origin = hitPosition - ng * epsilon;
            }
            if (MaxComponent(throughput) <= 0.0) break;
            if (bounce >= kRouletteStart) {
                float survive = min(MaxComponent(throughput), 0.95);
                if (NextFloat() >= survive) break;
                throughput /= survive;
            }
            ray = MakeRay(origin, wi, kInfinity);
            bsdfPdf = 0.0;
            continue;
        }

        // Smooth shading can turn the normal away from the viewer at silhouettes, where the BRDF would
        // be black: use the geometric normal there.
        if (dot(n, wo) <= 0.0) n = ng;
        float NoV = clamp(dot(n, wo), 0.0, 1.0);
        Brdf brdf = MakeBrdf(baseColor, metallic, roughness, mat.reflectance, NoV);
        float specularProbability = SpecularProbability(brdf);

        for (uint l = 0u; l < lightCount; ++l) {
            Light light = lights[l];
            float3 wi;
            float3 li = light.color * light.intensity;
            Ray shadow = MakeRay(origin, float3(0.0, 0.0, 0.0), kInfinity);
            if (light.type == 0) {   // directional
                wi = -normalize(light.direction);
            } else {
                float3 toLight = light.position - origin;
                float dist = length(toLight);
                wi = toLight / dist;
                li *= PointAttenuation(dist, light.range);
                shadow.tMax = dist;
            }
            float cosTheta = dot(n, wi);
            if (cosTheta <= 0.0 || dot(ng, wi) <= 0.0 || MaxComponent(li) <= 0.0) continue;
            shadow.direction = wi;
            if (light.castShadows != 0) {
                if (hasTranslucent != 0) {
                    li *= ShadowVisibility(shadow);
                    if (MaxComponent(li) <= 0.0) continue;
                } else if (Occluded(shadow)) {
                    continue;
                }
            }
            radiance += throughput * BrdfEval(brdf, n, wo, wi) * li * cosTheta;
        }

        // Next-event estimation for the environment.
        if (environmentRes > 0) {
            float u0 = NextFloat();
            float2 u = NextFloat2();
            float lightPdf;
            float3 wi = SampleEnvironment(u0, u.x, u.y, lightPdf);
            float cosTheta = dot(n, wi);
            if (lightPdf > 0.0 && cosTheta > 0.0 && dot(ng, wi) > 0.0) {
                Ray shadow = MakeRay(origin, wi, kInfinity);
                float visibility = 0.0;
                if (hasTranslucent != 0) visibility = ShadowVisibility(shadow);
                else visibility = Occluded(shadow) ? 0.0 : 1.0;
                if (visibility > 0.0) {
                    float weight = MisWeight(lightPdf, Pdf(brdf, specularProbability, n, wo, wi));
                    radiance += throughput * BrdfEval(brdf, n, wo, wi) * Sky(wi)
                                * (visibility * cosTheta * weight / lightPdf);
                }
            }
        }

        bool specularLobe = NextFloat() < specularProbability;
        float2 xi = NextFloat2();
        float3 t, b;
        BuildOrthonormalBasis(n, t, b);
        float3 localDir;
        if (specularLobe) {
            float3 v = float3(dot(wo, t), dot(wo, b), dot(wo, n));
            float3 h = SampleGgxVisibleNormal(v, brdf.alpha, xi);
            localDir = h * (2.0 * dot(v, h)) - v;
        } else {
            localDir = SampleCosineHemisphere(xi);
        }
        float3 wi = normalize(t * localDir.x + b * localDir.y + n * localDir.z);
        float cosTheta = dot(n, wi);
        if (cosTheta <= 0.0 || dot(ng, wi) <= 0.0) break;
        float pdf = Pdf(brdf, specularProbability, n, wo, wi);
        if (pdf <= 0.0) break;
        throughput *= BrdfEval(brdf, n, wo, wi) * cosTheta / pdf;
        if (MaxComponent(throughput) <= 0.0) break;

        if (bounce >= kRouletteStart) {
            float survive = min(MaxComponent(throughput), 0.95);
            if (NextFloat() >= survive) break;
            throughput /= survive;
        }
        bsdfPdf = pdf;
        ray = MakeRay(origin, wi, kInfinity);
    }
    return radiance;
}

// Tone mapping operators: port of ToneMap() in core/include/cr/ToneMap.h and of shaders/glsl/tonemap.glsl, change them together.
float3 Uncharted2Partial(float3 x)
{
    const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
    return (x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F) - E / F;
}

float3 ToneMap(float3 c, int mapper)
{
    c = max(c, 0.0);
    if (mapper == 1)
        return min(c, 1.0);
    if (mapper == 2)
        return min(Uncharted2Partial(c * 2.0) / Uncharted2Partial(float3(11.2, 11.2, 11.2)), 1.0);
    if (mapper == 3)
        return min((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 1.0);
    return c / (1.0 + c);
}

uint ToPixel(float3 c)
{
    c *= exposure;
    c = ToneMap(c, toneMapper);
    c = float3(Pow(c.r, invGamma), Pow(c.g, invGamma), Pow(c.b, invGamma));
    uint3 bytes = (uint3)(clamp(c, 0.0, 1.0) * 255.0 + 0.5);
    return bytes.r | (bytes.g << 8) | (bytes.b << 16) | 0xff000000u;
}

// Debug views (cr::DebugView, PtDebugColor in PathTracing.h): the data of the first visible surface, raw, unlit.
float3 DebugColor(Ray ray)
{
    for (int step = 0; step < kMaxBounces; ++step) {
        Hit hit;
        if (!Trace(ray, hit)) break;
        Triangle tri = triangles[hit.primitive];
        Material mat = materials[tri.material];
        precise float3 hitPosition = ray.origin + ray.direction * hit.t;
        float w = 1.0 - hit.u - hit.v;
        float2 uv = HitUv(tri, hit);
        float3 baseColor = mat.baseColor;
        float alpha = mat.opacity;
        if (mat.baseColorTexture >= 0) {
            float4 texel = SampleTexture(mat.baseColorTexture, uv, true);
            baseColor *= texel.rgb;
            alpha *= texel.a;
        }
        bool seeThrough = mat.blend != 0 ? alpha <= 0.0 : alpha < 0.5;
        if (seeThrough) {
            ray.origin = hitPosition + ray.direction * epsilon;
            ray.tMax = kInfinity;
            continue;
        }

        if (debugView == 1) return baseColor;
        if (debugView == 2) {
            float3 wo = -ray.direction;
            float3 ng = tri.geometricNormal;
            float3 n = normalize(tri.n0 * w + tri.n1 * hit.u + tri.n2 * hit.v);
            if (dot(ng, wo) < 0.0) ng = -ng;
            bool backFace = dot(n, ng) < 0.0;
            float3 mapped = n;
            if (mat.normalTexture >= 0)
                mapped = MapNormal(mat.normalTexture, uv, n, tri.t0 * w + tri.t1 * hit.u + tri.t2 * hit.v);
            if (backFace) {
                n = -n;
                mapped = -mapped;
            }
            if (mat.normalTexture >= 0 && dot(mapped, wo) > 0.0) n = mapped;
            if (dot(n, wo) <= 0.0) n = ng;
            return n * 0.5 + 0.5;
        }
        if (debugView == 3 || debugView == 4) {
            float metallic = mat.metallic;
            float roughness = mat.roughness;
            if (mat.metallicRoughnessTexture >= 0) {
                float4 texel = SampleTexture(mat.metallicRoughnessTexture, uv, false);
                roughness *= texel.g;
                metallic *= texel.b;
            }
            float value = debugView == 3 ? clamp(roughness, kMIN_ROUGHNESS, 1.0) : metallic;
            return float3(value, value, value);
        }
        if (debugView == 5) {
            float occlusion = mat.ambientOcclusion;
            if (mat.occlusionTexture >= 0) occlusion *= SampleTexture(mat.occlusionTexture, uv, false).r;
            return float3(occlusion, occlusion, occlusion);
        }
        if (debugView == 6) {
            float3 emissive = mat.emissive;
            if (mat.emissiveTexture >= 0) emissive *= SampleTexture(mat.emissiveTexture, uv, true).rgb;
            return emissive;
        }
        return float3(alpha, alpha, alpha);
    }
    return float3(0.0, 0.0, 0.0);
}

uint ToRawPixel(float3 c)
{
    uint3 bytes = (uint3)(clamp(c, 0.0, 1.0) * 255.0 + 0.5);
    return bytes.r | (bytes.g << 8) | (bytes.b << 16) | 0xff000000u;
}

[shader("raygeneration")]
void RayGen()
{
    int x = int(DispatchRaysIndex().x), y = int(DispatchRaysIndex().y);
    uint pixel = uint(y * width + x);
    if (debugView != 0) {
        precise float2 dndc = float2((float(x) + 0.5) / float(width) * 2.0 - 1.0,
                                     1.0 - (float(y) + 0.5) / float(height) * 2.0);
        precise float3 ddirection = normalize(forward + dndc.x * right + dndc.y * up);
        float3 value = DebugColor(MakeRay(position, ddirection, kInfinity));
        accum[pixel] = value;
        pixels[pixel] = ToRawPixel(value);
        return;
    }
    // `samples` samples per dispatch, numbered from sampleIndex: the same streams and the same sums as one sample per dispatch.
    // The first sample starts from zero: no buffer clear is needed on restart.
    float3 sum = sampleIndex == 0u ? float3(0.0, 0.0, 0.0) : accum[pixel];
    for (uint s = 0u; s < samples; ++s) {
        SeedRng(uint64_t(pixel), uint64_t(sampleIndex + s));
        float2 jitter = NextFloat2();
        precise float2 ndc = float2((float(x) + jitter.x) / float(width) * 2.0 - 1.0,
                                    1.0 - (float(y) + jitter.y) / float(height) * 2.0);
        precise float3 direction = normalize(forward + ndc.x * right + ndc.y * up);

        float3 l = TracePath(MakeRay(position, direction, kInfinity));
        if (!any(isnan(l)) && !any(isinf(l))) sum += l;
    }
    accum[pixel] = sum;
    pixels[pixel] = ToPixel(sum * (1.0 / float(sampleIndex + samples)));
}

[shader("miss")]
void Miss(inout Payload payload) { payload.hitTriangle = -1; }

// Only the triangle: RayGen recomputes t, u, v the way the CPU and CUDA kernels do.
[shader("closesthit")]
void ClosestHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    payload.hitTriangle = PrimitiveIndex();
}
