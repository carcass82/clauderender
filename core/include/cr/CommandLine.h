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
	CommandLine(i32 inArgc, char** inArgv);

	bool Has(const cr::String& inKey) const;
	cr::String Get(const cr::String& inKey, const cr::String& inFallback = {}) const;
	i32 GetInt(const cr::String& inKey, i32 inFallback) const;
	f32 GetFloat(const cr::String& inKey, f32 inFallback) const;

private:
	cr::HashMap<cr::String, cr::String> Values;
};

} // namespace cr
