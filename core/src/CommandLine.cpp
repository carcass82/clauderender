#include "cr/CommandLine.h"

#include "cr/base/String.h"

namespace cr
{

CommandLine::CommandLine(int inArgc, char** inArgv)
{
	for (int i = 1; i < inArgc; ++i)
	{
		cr::String arg = inArgv[i];
		if (!arg.starts_with("--"))
		{
			continue;
		}
		arg = arg.substr(2);
		// "--key=value", "--key value" or a bare "--flag".
		if (auto eq = arg.find('='); eq != cr::String::npos)
		{
			Values[arg.substr(0, eq)] = arg.substr(eq + 1);
		}
		else if (i + 1 < inArgc && cr::StringView(inArgv[i + 1]).substr(0, 2) != "--")
		{
			Values[arg] = inArgv[++i];
		}
		else
		{
			Values[arg] = "";
		}
	}
}

bool CommandLine::Has(const cr::String& inKey) const
{
	return Values.contains(inKey);
}

cr::String CommandLine::Get(const cr::String& inKey, const cr::String& inFallback) const
{
	auto it = Values.find(inKey);
	return it != Values.end() && !it->second.empty() ? it->second : inFallback;
}

int CommandLine::GetInt(const cr::String& inKey, int inFallback) const
{
	cr::String text = Get(inKey);
	int value = inFallback;
	if (!text.empty() && !cr::ParseNumber(text, value))
	{
		return inFallback;
	}
	return value;
}

float CommandLine::GetFloat(const cr::String& inKey, float inFallback) const
{
	const cr::String text = Get(inKey);
	float value = inFallback;
	if (!text.empty() && !cr::ParseNumber(text, value))
	{
		return inFallback;
	}
	return value;
}

} // namespace cr
