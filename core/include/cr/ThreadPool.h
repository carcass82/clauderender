#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Thread.h"

namespace cr
{

// A fixed set of worker threads that run ParallelFor() jobs.
// Work items are handed out one by one from an atomic counter, so uneven items balance out.
class CR_API ThreadPool
{
public:
	explicit ThreadPool(unsigned inThreadCount = 0); // 0 = one per hardware thread
	~ThreadPool();
	ThreadPool(const ThreadPool&) = delete;
	ThreadPool& operator=(const ThreadPool&) = delete;

	// Number of threads working on a job, including the calling thread.
	unsigned Size() const { return unsigned(Workers.size()) + 1; }

	// Calls fn(i) for every i in [0, count) and returns when all calls are done.
	// The calling thread helps. Not reentrant: do not call ParallelFor from inside fn.
	void ParallelFor(int inCount, const cr::Function<void(int)>& inFn);

private:
	void WorkerLoop(cr::StopToken inStop);
	void RunItems(const cr::Function<void(int)>& inFn);

	cr::Mutex Mutex;
	cr::ConditionVariableAny Wake;
	cr::ConditionVariable Done;
	const cr::Function<void(int)>* Job = nullptr;
	cr::Atomic<int> Next{0};
	int Count = 0;
	unsigned Busy = 0;
	u64 Generation = 0;
	cr::Array<cr::Thread> Workers; // last: joined before the members above are destroyed
};

} // namespace cr
