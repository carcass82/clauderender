#include "cr/Log.h"

#include <cstdio>
#include <mutex>

namespace cr
{

void LogMessage(LogLevel inLevel, std::string_view inMessage)
{
	static std::mutex mutex;
	static const char* const kPREFIXES[] = {"[debug] ", "[info] ", "[warn] ", "[error] "};
	while (!inMessage.empty() && (inMessage.back() == '\n' || inMessage.back() == '\r' || inMessage.back() == ' '))
	{
		inMessage.remove_suffix(1);
	}
	std::lock_guard lock(mutex);
	FILE* out = inLevel >= LogLevel::eWARNING ? stderr : stdout;
	std::fprintf(out, "%s%.*s\n", kPREFIXES[int(inLevel)], int(inMessage.size()), inMessage.data());
	std::fflush(out);
}

} // namespace cr
