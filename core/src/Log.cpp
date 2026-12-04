#include "cr/Log.h"

#include <cstdio>
#include <mutex>

namespace cr {

void LogMessage(LogLevel level, std::string_view message)
{
    static std::mutex mutex;
    static const char* const prefixes[] = {"[debug] ", "[info] ", "[warn] ", "[error] "};
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r' || message.back() == ' '))
        message.remove_suffix(1);
    std::lock_guard lock(mutex);
    FILE* out = level >= LogLevel::Warning ? stderr : stdout;
    std::fprintf(out, "%s%.*s\n", prefixes[int(level)], int(message.size()), message.data());
    std::fflush(out);
}

} // namespace cr
