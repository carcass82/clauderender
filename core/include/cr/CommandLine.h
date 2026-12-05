#pragma once

#include "cr/Platform.h"

#include <string>
#include <unordered_map>

namespace cr
{

// Parses "--key value" and "--flag" style arguments.
class CR_API CommandLine
{
public:
	CommandLine() = default;
	CommandLine(int argc, char** argv);

	bool Has(const std::string& key) const;
	std::string Get(const std::string& key, const std::string& fallback = {}) const;
	int GetInt(const std::string& key, int fallback) const;
	float GetFloat(const std::string& key, float fallback) const;

private:
	std::unordered_map<std::string, std::string> m_values;
};

} // namespace cr
