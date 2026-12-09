#include "cr/ToneMapNames.h"

#include "cr/Types.h"
#include "cr/base/Algorithm.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

const cr::Array<cr::String>& ToneMapperNames()
{
	static const cr::Array<cr::String> names = {"Reinhard", "Linear", "Uncharted2", "ACES"};
	return names;
}

namespace
{

// Lower case without separators.
cr::String Canonical(const cr::String& inText)
{
	cr::String text;
	for (const char c : inText)
	{
		if (c != ' ' && c != '-' && c != '_')
		{
			text.push_back(char(cr::ToLower(c)));
		}
	}
	return text;
}

} // namespace

bool ParseToneMapper(const cr::String& inName, ToneMapper& outMapper)
{
	const cr::String wanted = Canonical(inName);
	const cr::Array<cr::String>& names = ToneMapperNames();
	for (usize i = 0; i < names.size(); ++i)
	{
		if (Canonical(names[i]) == wanted)
		{
			outMapper = ToneMapper(i);
			return true;
		}
	}
	return false;
}

} // namespace cr
