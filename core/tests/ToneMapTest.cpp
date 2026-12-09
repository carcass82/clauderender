// Self-test of the tone mapping operators in cr/ToneMap.h and of their names.
#include "cr/ToneMap.h"
#include "cr/ToneMapNames.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace
{

i32 Failures = 0;

void Check(bool inOk, const char* inWhat, i32 inMapper)
{
	if (!inOk)
	{
		cr::Print("%s: operator %d\n", inWhat, inMapper);
		++Failures;
	}
}

f32 Map(f32 inValue, i32 inMapper)
{
	return cr::ToneMap(cr::Float3(inValue), inMapper).x;
}

} // namespace

int main()
{
	const cr::Array<cr::String>& names = cr::ToneMapperNames();
	Check(i32(names.size()) == i32(cr::ToneMapper::eCOUNT), "name count", 0);

	for (i32 mapper = 0; mapper < i32(cr::ToneMapper::eCOUNT); ++mapper)
	{
		Check(cr::Abs(Map(0.0f, mapper)) < 1e-6f, "ToneMap(0) is 0", mapper); // Uncharted2: rounding
		Check(Map(-1.0f, mapper) == Map(0.0f, mapper), "negative input is 0", mapper);
		f32 previous = 0.0f;
		for (i32 i = 1; i <= 2000; ++i)
		{
			const f32 value = Map(f32(i) * 0.01f, mapper); // 0.01 .. 20
			Check(value >= previous, "monotone", mapper);
			Check(value <= 1.0f, "at most 1", mapper);
			previous = value;
		}
		Check(Map(1000.0f, mapper) > 0.95f, "white is close to 1", mapper);
		// Channels are independent.
		const cr::Float3 rgb = cr::ToneMap(cr::Float3(0.25f, 1.0f, 4.0f), mapper);
		Check(rgb.x == Map(0.25f, mapper) && rgb.y == Map(1.0f, mapper) && rgb.z == Map(4.0f, mapper), "per channel", mapper);

		cr::ToneMapper parsed = cr::ToneMapper::eCOUNT;
		Check(cr::ParseToneMapper(names[usize(mapper)], parsed) && i32(parsed) == mapper, "name round trip", mapper);
	}

	const i32 linear = i32(cr::ToneMapper::eLINEAR);
	Check(Map(0.4f, linear) == 0.4f && Map(3.0f, linear) == 1.0f, "linear clamps", linear);
	for (const f32 c : {0.1f, 1.0f, 7.0f})
	{
		Check(cr::Abs(Map(c, i32(cr::ToneMapper::eREINHARD)) - c / (1.0f + c)) < 1e-6f, "reinhard c / (1 + c)", 0);
	}
	Check(cr::Abs(Map(1.0f, i32(cr::ToneMapper::eACES)) - 0.8038f) < 1e-3f, "aces at 1", i32(cr::ToneMapper::eACES));

	cr::ToneMapper parsed = cr::ToneMapper::eREINHARD;
	Check(cr::ParseToneMapper("uncharted-2", parsed) && parsed == cr::ToneMapper::eUNCHARTED2, "spelling uncharted-2", 2);
	Check(cr::ParseToneMapper("ACES", parsed) && parsed == cr::ToneMapper::eACES, "spelling ACES", 3);
	Check(!cr::ParseToneMapper("filmic", parsed), "unknown name", 0);

	if (Failures == 0)
	{
		cr::Print("tonemap: ok\n");
	}
	return Failures == 0 ? 0 : 1;
}
