#include "cr/CommandLine.h"

#include <charconv>

namespace cr
{

CommandLine::CommandLine(int inArgc, char** inArgv)
{
	for (int i = 1; i < inArgc; ++i)
	{
		std::string arg = inArgv[i];
		if (!arg.starts_with("--"))
		{
			continue;
		}
		arg = arg.substr(2);
		// "--key=value", "--key value" or a bare "--flag".
		if (auto eq = arg.find('='); eq != std::string::npos)
		{
			Values[arg.substr(0, eq)] = arg.substr(eq + 1);
		}
		else if (i + 1 < inArgc && std::string_view(inArgv[i + 1]).substr(0, 2) != "--")
		{
			Values[arg] = inArgv[++i];
		}
		else
		{
			Values[arg] = "";
		}
	}
}

bool CommandLine::Has(const std::string& inKey) const
{
	return Values.contains(inKey);
}

std::string CommandLine::Get(const std::string& inKey, const std::string& inFallback) const
{
	auto it = Values.find(inKey);
	return it != Values.end() && !it->second.empty() ? it->second : inFallback;
}

int CommandLine::GetInt(const std::string& inKey, int inFallback) const
{
	std::string text = Get(inKey);
	int value = inFallback;
	if (!text.empty() && std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc())
	{
		return inFallback;
	}
	return value;
}

float CommandLine::GetFloat(const std::string& inKey, float inFallback) const
{
	const std::string text = Get(inKey);
	float value = inFallback;
	if (!text.empty() && std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc())
	{
		return inFallback;
	}
	return value;
}

} // namespace cr
