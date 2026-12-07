#include "cr/Log.h"

#include "cr/base/String.h"
#include "cr/base/Thread.h"

namespace cr
{

void LogMessage(LogLevel inLevel, cr::StringView inMessage)
{
	static cr::Mutex mutex;
	static const char* const kPREFIXES[] = {"[debug] ", "[info] ", "[warn] ", "[error] "};
	while (!inMessage.empty() && (inMessage.back() == '\n' || inMessage.back() == '\r' || inMessage.back() == ' '))
	{
		inMessage.remove_suffix(1);
	}
	cr::LockGuard lock(mutex);
	cr::WriteLine(inLevel >= LogLevel::eWARNING, kPREFIXES[int(inLevel)], inMessage);
}

} // namespace cr
