#pragma once

#include "cr/HostDevice.h"

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cmath>
#include <cstdint>

namespace cr {

// PCG32 random number generator (O'Neill, pcg-random.org). Small, fast, good quality.
// Use a different `sequence` per pixel / thread to get independent streams.
class Pcg32 {
public:
    CR_HD explicit Pcg32(uint64_t seed = 0x853c49e6748fea9bULL, uint64_t sequence = 0xda3e39cb94b95bdbULL)
    {
        m_inc = (sequence << 1u) | 1u;
        NextUInt();
        m_state += seed;
        NextUInt();
    }

    CR_HD uint32_t NextUInt()
    {
        uint64_t old = m_state;
        m_state = old * 6364136223846793005ULL + m_inc;
        auto xorShifted = uint32_t(((old >> 18u) ^ old) >> 27u);
        auto rot = uint32_t(old >> 59u);
        return (xorShifted >> rot) | (xorShifted << ((32u - rot) & 31u));
    }

    // Uniform in [0, 1).
    CR_HD float NextFloat() { return float(NextUInt() >> 8) * 0x1p-24f; }
    CR_HD glm::vec2 NextFloat2() { return {NextFloat(), NextFloat()}; }

private:
    uint64_t m_state = 0;
    uint64_t m_inc = 1;
};

// Builds tangent t and bitangent b so that (t, b, n) is orthonormal. n must be unit length.
// Duff et al., "Building an Orthonormal Basis, Revisited" (JCGT 2017).
CR_HD inline void BuildOrthonormalBasis(const glm::vec3& n, glm::vec3& t, glm::vec3& b)
{
    float sign = ::copysignf(1.0f, n.z);   // not std::: host-only in CUDA device code with MSVC
    float a = -1.0f / (sign + n.z);
    float c = n.x * n.y * a;
    t = glm::vec3(1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x);
    b = glm::vec3(c, sign + n.y * n.y * a, -n.y);
}

// Direction around +Z with pdf = cos(theta) / pi.
CR_HD inline glm::vec3 SampleCosineHemisphere(const glm::vec2& u)
{
    float r = std::sqrt(u.x);
    float phi = glm::two_pi<float>() * u.y;
    return {r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0f, 1.0f - u.x))};
}

CR_HD inline float CosineHemispherePdf(float cosTheta) { return cosTheta * glm::one_over_pi<float>(); }

// Direction around +Z with pdf = (n + 1) / (2 pi) * cos(theta)^n (Phong lobe).
CR_HD inline glm::vec3 SamplePhongLobe(const glm::vec2& u, float exponent)
{
    float cosTheta = std::pow(u.x, 1.0f / (exponent + 1.0f));
    float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = glm::two_pi<float>() * u.y;
    return {sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta};
}

CR_HD inline float PhongLobePdf(float cosTheta, float exponent)
{
    return cosTheta <= 0.0f ? 0.0f
                            : (exponent + 1.0f) * glm::one_over_two_pi<float>() * std::pow(cosTheta, exponent);
}

} // namespace cr
