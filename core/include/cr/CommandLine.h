#pragma once

#include "cr/Platform.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

// Parses "--key value" and "--flag" style arguments.
class CR_API CommandLine
{
public:
	CommandLine() = default;
	CommandLine(int inArgc, char** inArgv);

	bool Has(const cr::String& inKey) const;
	cr::String Get(const cr::String& inKey, const cr::String& inFallback = {}) const;
	int GetInt(const cr::String& inKey, int inFallback) const;
	float GetFloat(const cr::String& inKey, float inFallback) const;

private:
	cr::HashMap<cr::String, cr::String> Values;
};

} // namespace cr
