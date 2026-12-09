#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"

namespace cr
{

// Peak resident memory (working set) of this process so far, in bytes; 0 if the platform cannot tell.
CR_API u64 PeakMemoryBytes();

} // namespace cr
