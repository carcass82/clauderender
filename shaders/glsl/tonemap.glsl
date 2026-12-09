// Tone mapping operators: port of ToneMap() in core/include/cr/ToneMap.h and of shaders/hlsl/pathtrace.hlsl, change them together.
// `mapper` is a cr::ToneMapper: 0 Reinhard, 1 Linear, 2 Uncharted2, 3 ACES.

vec3 Uncharted2Partial(vec3 x)
{
    const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
    return (x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F) - E / F;
}

vec3 ToneMap(vec3 c, int mapper)
{
    c = max(c, vec3(0.0));
    if (mapper == 1)
        return min(c, vec3(1.0));
    if (mapper == 2)
        return min(Uncharted2Partial(c * 2.0) / Uncharted2Partial(vec3(11.2)), vec3(1.0));
    if (mapper == 3)
        return min((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3(1.0));
    return c / (1.0 + c);
}

// Inverse of ToneMap(), closed form (the opaque image of the raster kernels is read back tone mapped: glass refraction).
// Reinhard: x = y / (1 - y), kept exactly as before. Linear: x = y. ACES and Uncharted2 are ratios of two quadratics, so y = f(x) is a quadratic in x.
// `y` stays below 1 - 1/255: a saturated pixel has no recoverable radiance.
vec3 InverseToneMap(vec3 y, int mapper)
{
    if (mapper == 0)
        return y / max(1.0 - y, vec3(1.0 / 255.0));   // Reinhard
    y = clamp(y, vec3(0.0), vec3(1.0 - 1.0 / 255.0));
    if (mapper == 1)
        return y;
    if (mapper == 2)
    {
        // y = P(2x) / P(11.2) with P(t) = (t(At+CB)+DE)/(t(At+B)+DF) - E/F: with p = y P(11.2) + E/F,
        // A(p-1) t^2 + B(p-C) t + D(pF-E) = 0, t = 2x; a < 0 and c >= 0, the positive root is the one with -sqrt.
        const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
        vec3 p = y * Uncharted2Partial(vec3(11.2)).x + E / F;
        vec3 a = A * (p - 1.0);
        vec3 b = B * (p - C);
        vec3 c = D * (p * F - E);
        vec3 t = (-b - sqrt(max(b * b - 4.0 * a * c, vec3(0.0)))) / (2.0 * a);
        return 0.5 * t;
    }
    if (mapper == 3)
    {
        // y (2.43x^2 + 0.59x + 0.14) = 2.51x^2 + 0.03x: a x^2 + b x - 0.14 y = 0 with a > 0, the positive root.
        vec3 a = 2.51 - 2.43 * y;
        vec3 b = 0.03 - 0.59 * y;
        return (-b + sqrt(b * b + 0.56 * y * a)) / (2.0 * a);
    }
    return y / (1.0 - y);   // unknown operator: Reinhard
}
