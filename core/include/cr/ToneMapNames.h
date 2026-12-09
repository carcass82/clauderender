#pragma once

#include "cr/Platform.h"
#include "cr/ToneMap.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

// Display names in ToneMapper order ("Reinhard", "Linear", ...): the entries of a selector.
CR_API const cr::Array<cr::String>& ToneMapperNames();

// By name, ignoring case, spaces, '-' and '_' ("uncharted2", "Uncharted-2", "aces"). False if unknown.
CR_API bool ParseToneMapper(const cr::String& inName, ToneMapper& outMapper);

} // namespace cr
