#include "cr/ThreadPool.h"
#include "cr/Types.h"

#include <algorithm>

namespace cr
{

ThreadPool::ThreadPool(unsigned inThreadCount)
{
	if (inThreadCount == 0)
	{
		inThreadCount = std::max(1u, std::thread::hardware_concurrency());
	}
	for (unsigned i = 1; i < inThreadCount; ++i) // the caller is the last thread
	{
		Workers.emplace_back([this](std::stop_token inStop) { WorkerLoop(inStop); });
	}
}

ThreadPool::~ThreadPool()
{
	for (auto& worker : Workers)
	{
		worker.request_stop();
	}
	Wake.notify_all();
	Workers.clear(); // joins
}

void ThreadPool::RunItems(const std::function<void(int)>& inFn)
{
	for (int i = Next.fetch_add(1); i < Count; i = Next.fetch_add(1))
	{
		inFn(i);
	}
}

void ThreadPool::ParallelFor(int inCount, const std::function<void(int)>& inFn)
{
	if (inCount <= 0)
	{
		return;
	}
	{
		std::lock_guard lock(Mutex);
		Job = &inFn;
		Count = inCount;
		Next = 0;
		Busy = unsigned(Workers.size());
		++Generation;
	}
	Wake.notify_all();
	RunItems(inFn);

	std::unique_lock lock(Mutex);
	Done.wait(lock, [this] { return Busy == 0; });
	Job = nullptr;
}

void ThreadPool::WorkerLoop(std::stop_token inStop)
{
	u64 seen = 0;
	while (true)
	{
		const std::function<void(int)>* job = nullptr;
		{
			std::unique_lock lock(Mutex);
			if (!Wake.wait(lock, inStop, [&] { return Generation != seen; }))
			{
				return; // stop requested
			}
			seen = Generation;
			job = Job;
		}
		RunItems(*job);
		std::lock_guard lock(Mutex);
		if (--Busy == 0)
		{
			Done.notify_one();
		}
	}
}

} // namespace cr
