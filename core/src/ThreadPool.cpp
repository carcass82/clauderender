#include "cr/ThreadPool.h"

#include <algorithm>

namespace cr {

ThreadPool::ThreadPool(unsigned threadCount)
{
    if (threadCount == 0)
        threadCount = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned i = 1; i < threadCount; ++i)   // the caller is the last thread
        m_workers.emplace_back([this](std::stop_token stop) { WorkerLoop(stop); });
}

ThreadPool::~ThreadPool()
{
    for (auto& worker : m_workers) worker.request_stop();
    m_wake.notify_all();
    m_workers.clear();   // joins
}

void ThreadPool::RunItems(const std::function<void(int)>& fn)
{
    for (int i = m_next.fetch_add(1); i < m_count; i = m_next.fetch_add(1))
        fn(i);
}

void ThreadPool::ParallelFor(int count, const std::function<void(int)>& fn)
{
    if (count <= 0) return;
    {
        std::lock_guard lock(m_mutex);
        m_job = &fn;
        m_count = count;
        m_next = 0;
        m_busy = unsigned(m_workers.size());
        ++m_generation;
    }
    m_wake.notify_all();
    RunItems(fn);

    std::unique_lock lock(m_mutex);
    m_done.wait(lock, [this] { return m_busy == 0; });
    m_job = nullptr;
}

void ThreadPool::WorkerLoop(std::stop_token stop)
{
    uint64_t seen = 0;
    while (true) {
        const std::function<void(int)>* job = nullptr;
        {
            std::unique_lock lock(m_mutex);
            if (!m_wake.wait(lock, stop, [&] { return m_generation != seen; }))
                return;   // stop requested
            seen = m_generation;
            job = m_job;
        }
        RunItems(*job);
        std::lock_guard lock(m_mutex);
        if (--m_busy == 0) m_done.notify_one();
    }
}

} // namespace cr
