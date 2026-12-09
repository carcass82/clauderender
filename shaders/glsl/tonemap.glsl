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

// One channel of the inverse: the radiance whose tone mapped value is `y`, by bisection (the curves are monotone).
float InverseToneMapChannel(float y, int mapper)
{
    y = min(y, 1.0 - 1.0 / 255.0);
    float lo = 0.0;
    float hi = 64.0;
    for (int i = 0; i < 14; ++i)
    {
        float mid = 0.5 * (lo + hi);
        if (ToneMap(vec3(mid), mapper).x < y)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

vec3 InverseToneMap(vec3 y, int mapper)
{
    if (mapper == 0)
        return y / max(1.0 - y, vec3(1.0 / 255.0));   // closed form of Reinhard
    return vec3(InverseToneMapChannel(y.r, mapper), InverseToneMapChannel(y.g, mapper), InverseToneMapChannel(y.b, mapper));
}
