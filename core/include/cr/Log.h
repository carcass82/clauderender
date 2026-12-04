#pragma once

#include "cr/Platform.h"

#include <format>
#include <string_view>

namespace cr {

enum class LogLevel { Debug, Info, Warning, Error };

// Trailing newlines / spaces in `message` are dropped (third-party error strings often have them).
CR_API void LogMessage(LogLevel level, std::string_view message);

template <typename... Args>
void LogDebug(std::format_string<Args...> fmt, Args&&... args)
{
    LogMessage(LogLevel::Debug, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
void LogInfo(std::format_string<Args...> fmt, Args&&... args)
{
    LogMessage(LogLevel::Info, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
void LogWarning(std::format_string<Args...> fmt, Args&&... args)
{
    LogMessage(LogLevel::Warning, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
void LogError(std::format_string<Args...> fmt, Args&&... args)
{
    LogMessage(LogLevel::Error, std::format(fmt, std::forward<Args>(args)...));
}

} // namespace cr
