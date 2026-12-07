#include "cr/ThreadPool.h"

#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"
#include "cr/base/Thread.h"

namespace cr
{

ThreadPool::ThreadPool(u32 inThreadCount)
{
	if (inThreadCount == 0)
	{
		inThreadCount = cr::Max(1u, cr::HardwareThreadCount());
	}
	for (u32 i = 1; i < inThreadCount; ++i) // the caller is the last thread
	{
		Workers.emplace_back([this](cr::StopToken inStop) { WorkerLoop(inStop); });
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

void ThreadPool::RunItems(const cr::Function<void(i32)>& inFn)
{
	for (i32 i = Next.fetch_add(1); i < Count; i = Next.fetch_add(1))
	{
		inFn(i);
	}
}

void ThreadPool::ParallelFor(i32 inCount, const cr::Function<void(i32)>& inFn)
{
	if (inCount <= 0)
	{
		return;
	}
	{
		cr::LockGuard lock(Mutex);
		Job = &inFn;
		Count = inCount;
		Next = 0;
		Busy = u32(Workers.size());
		++Generation;
	}
	Wake.notify_all();
	RunItems(inFn);

	cr::UniqueLock lock(Mutex);
	Done.wait(lock, [this] { return Busy == 0; });
	Job = nullptr;
}

void ThreadPool::WorkerLoop(cr::StopToken inStop)
{
	u64 seen = 0;
	while (true)
	{
		const cr::Function<void(i32)>* job = nullptr;
		{
			cr::UniqueLock lock(Mutex);
			if (!Wake.wait(lock, inStop, [&] { return Generation != seen; }))
			{
				return; // stop requested
			}
			seen = Generation;
			job = Job;
		}
		RunItems(*job);
		cr::LockGuard lock(Mutex);
		if (--Busy == 0)
		{
			Done.notify_one();
		}
	}
}

} // namespace cr
