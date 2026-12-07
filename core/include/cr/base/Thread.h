#pragma once

#include "cr/Types.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stop_token>
#include <thread>

namespace cr
{

using Thread = std::jthread; // joins on destruction
using StopToken = std::stop_token;
using Mutex = std::mutex;
template<class M>
using LockGuard = std::lock_guard<M>;
template<class M>
using UniqueLock = std::unique_lock<M>;
using ConditionVariable = std::condition_variable;
using ConditionVariableAny = std::condition_variable_any;
template<class T>
using Atomic = std::atomic<T>;

inline u32 HardwareThreadCount()
{
	return std::thread::hardware_concurrency();
}

} // namespace cr
