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
	CommandLine(int inArgc, char** inArgv);

	bool Has(const std::string& inKey) const;
	std::string Get(const std::string& inKey, const std::string& inFallback = {}) const;
	int GetInt(const std::string& inKey, int inFallback) const;
	float GetFloat(const std::string& inKey, float inFallback) const;

private:
	std::unordered_map<std::string, std::string> Values;
};

} // namespace cr
