#pragma once

#include "cr/HostDevice.h"
#include "cr/Types.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// Tone mapping operator: maps `radiance * exposure` to [0, 1] before the gamma encoding, per channel, on every render kernel.
//   eREINHARD    c / (1 + c)
//   eLINEAR      clamp(c, 0, 1)
//   eUNCHARTED2  Hable's filmic curve (exposure bias 2, white point 11.2)
//   eACES        Narkowicz's fit of the ACES filmic curve
// The curves are also written in shaders/glsl/tonemap.glsl and shaders/hlsl/pathtrace.hlsl: keep them in step.
// This header is compiled for CUDA too: no strings here (see cr/ToneMapNames.h).
enum class ToneMapper : i32
{
	eREINHARD = 0, // the default; a zero-initialised value keeps the old behaviour
	eLINEAR,
	eUNCHARTED2,
	eACES,
	eCOUNT
};

namespace detail
{

// Hable's partial curve.
CR_HD inline cr::Float3 Uncharted2Partial(const cr::Float3& inX)
{
	constexpr f32 kA = 0.15f, kB = 0.50f, kC = 0.10f, kD = 0.20f, kE = 0.02f, kF = 0.30f;
	return (inX * (kA * inX + kC * kB) + kD * kE) / (inX * (kA * inX + kB) + kD * kF) - kE / kF;
}

} // namespace detail

// `inMapper` is a ToneMapper value (an i32 so that CUDA code needs no enum header). Negative input is treated as 0.
CR_HD inline cr::Float3 ToneMap(cr::Float3 inC, i32 inMapper)
{
	inC = cr::Max(inC, cr::Float3(0.0f));
	switch (ToneMapper(inMapper))
	{
	case ToneMapper::eLINEAR:
		return cr::Min(inC, cr::Float3(1.0f));
	case ToneMapper::eUNCHARTED2:
	{
		constexpr f32 kEXPOSURE_BIAS = 2.0f;
		constexpr f32 kWHITE = 11.2f;
		const cr::Float3 white = detail::Uncharted2Partial(cr::Float3(kWHITE));
		return cr::Min(detail::Uncharted2Partial(inC * kEXPOSURE_BIAS) / white, cr::Float3(1.0f));
	}
	case ToneMapper::eACES:
	{
		const cr::Float3 mapped = (inC * (2.51f * inC + 0.03f)) / (inC * (2.43f * inC + 0.59f) + 0.14f);
		return cr::Min(mapped, cr::Float3(1.0f));
	}
	default:
		return inC / (1.0f + inC);
	}
}

} // namespace cr
