#pragma once

#include "cr/Platform.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cr {

// A fixed set of worker threads that run ParallelFor() jobs.
// Work items are handed out one by one from an atomic counter, so uneven items balance out.
class CR_API ThreadPool {
public:
    explicit ThreadPool(unsigned threadCount = 0);   // 0 = one per hardware thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Number of threads working on a job, including the calling thread.
    unsigned Size() const { return unsigned(m_workers.size()) + 1; }

    // Calls fn(i) for every i in [0, count) and returns when all calls are done.
    // The calling thread helps. Not reentrant: do not call ParallelFor from inside fn.
    void ParallelFor(int count, const std::function<void(int)>& fn);

private:
    void WorkerLoop(std::stop_token stop);
    void RunItems(const std::function<void(int)>& fn);

    std::mutex m_mutex;
    std::condition_variable_any m_wake;
    std::condition_variable m_done;
    const std::function<void(int)>* m_job = nullptr;
    std::atomic<int> m_next{0};
    int m_count = 0;
    unsigned m_busy = 0;
    uint64_t m_generation = 0;
    std::vector<std::jthread> m_workers;   // last: joined before the members above are destroyed
};

} // namespace cr
