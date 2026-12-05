#include "cr/CommandLine.h"

#include <charconv>

namespace cr
{

CommandLine::CommandLine(int argc, char** argv)
{
	for (int i = 1; i < argc; ++i)
	{
		std::string arg = argv[i];
		if (!arg.starts_with("--"))
		{
			continue;
		}
		arg = arg.substr(2);
		// "--key=value", "--key value" or a bare "--flag".
		if (auto eq = arg.find('='); eq != std::string::npos)
		{
			m_values[arg.substr(0, eq)] = arg.substr(eq + 1);
		}
		else if (i + 1 < argc && std::string_view(argv[i + 1]).substr(0, 2) != "--")
		{
			m_values[arg] = argv[++i];
		}
		else
		{
			m_values[arg] = "";
		}
	}
}

bool CommandLine::Has(const std::string& key) const
{
	return m_values.contains(key);
}

std::string CommandLine::Get(const std::string& key, const std::string& fallback) const
{
	auto it = m_values.find(key);
	return it != m_values.end() && !it->second.empty() ? it->second : fallback;
}

int CommandLine::GetInt(const std::string& key, int fallback) const
{
	std::string text = Get(key);
	int value = fallback;
	if (!text.empty()
	    && std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc())
	{
		return fallback;
	}
	return value;
}

float CommandLine::GetFloat(const std::string& key, float fallback) const
{
	const std::string text = Get(key);
	float value = fallback;
	if (!text.empty()
	    && std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc())
	{
		return fallback;
	}
	return value;
}

} // namespace cr
