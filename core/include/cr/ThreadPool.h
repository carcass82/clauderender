#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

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
	void ParallelFor(int inCount, const std::function<void(int)>& inFn);

private:
	void WorkerLoop(std::stop_token inStop);
	void RunItems(const std::function<void(int)>& inFn);

	std::mutex Mutex;
	std::condition_variable_any Wake;
	std::condition_variable Done;
	const std::function<void(int)>* Job = nullptr;
	std::atomic<int> Next{0};
	int Count = 0;
	unsigned Busy = 0;
	u64 Generation = 0;
	std::vector<std::jthread> Workers; // last: joined before the members above are destroyed
};

} // namespace cr
