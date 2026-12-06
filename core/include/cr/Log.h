#pragma once

#include "cr/Platform.h"

#include <format>
#include <string_view>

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
CR_API void LogMessage(LogLevel inLevel, std::string_view inMessage);

template<typename... Args>
void LogDebug(std::format_string<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eDEBUG, std::format(inFmt, std::forward<Args>(inArgs)...));
}

template<typename... Args>
void LogInfo(std::format_string<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eINFO, std::format(inFmt, std::forward<Args>(inArgs)...));
}

template<typename... Args>
void LogWarning(std::format_string<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eWARNING, std::format(inFmt, std::forward<Args>(inArgs)...));
}

template<typename... Args>
void LogError(std::format_string<Args...> inFmt, Args&&... inArgs)
{
	LogMessage(LogLevel::eERROR, std::format(inFmt, std::forward<Args>(inArgs)...));
}

} // namespace cr
