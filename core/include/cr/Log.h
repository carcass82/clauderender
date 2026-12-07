#pragma once

#include "cr/Platform.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

enum class LogLevel
{
	eDEBUG,
	eINFO,
	eWARNING,
	eERROR
};

// Trailing newlines / spaces in `message` are dropped (third-party error strings often have them).
CR_API void LogMessage(LogLevel inLevel, cr::StringView inMessage);

template<typename... Args>
void LogDebug(cr::FormatPattern<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eDEBUG, cr::FormatString(inFmt, cr::Forward<Args>(inArgs)...));
}

template<typename... Args>
void LogInfo(cr::FormatPattern<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eINFO, cr::FormatString(inFmt, cr::Forward<Args>(inArgs)...));
}

template<typename... Args>
void LogWarning(cr::FormatPattern<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eWARNING, cr::FormatString(inFmt, cr::Forward<Args>(inArgs)...));
}

template<typename... Args>
void LogError(cr::FormatPattern<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eERROR, cr::FormatString(inFmt, cr::Forward<Args>(inArgs)...));
}

} // namespace cr
