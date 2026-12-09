#include "cr/base/Process.h"

#include "cr/Types.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace cr
{

u64 PeakMemoryBytes()
{
#if defined(_WIN32)
	PROCESS_MEMORY_COUNTERS counters{};
	counters.cb = sizeof(counters);
	if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
	{
		return 0;
	}
	return u64(counters.PeakWorkingSetSize);
#else
	struct rusage usage{};
	if (getrusage(RUSAGE_SELF, &usage) != 0)
	{
		return 0;
	}
#if defined(__APPLE__)
	return u64(usage.ru_maxrss); // bytes
#else
	return u64(usage.ru_maxrss) * 1024; // kilobytes
#endif
#endif
}

} // namespace cr
