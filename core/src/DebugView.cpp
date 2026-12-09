#include "cr/DebugView.h"

#include "cr/Types.h"
#include "cr/base/Algorithm.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr
{

const cr::Array<cr::String>& DebugViewNames()
{
	static const cr::Array<cr::String> names = {"None", "BaseColor", "Normal", "Roughness", "Metallic", "AmbientOcclusion", "Emissive", "Opacity"};
	return names;
}

namespace
{

// Lower case without separators.
cr::String Canonical(const cr::String& inText)
{
	cr::String text;
	for (const char c : inText)
	{
		if (c != ' ' && c != '-' && c != '_')
		{
			text.push_back(char(cr::ToLower(c)));
		}
	}
	return text;
}

} // namespace

bool ParseDebugView(const cr::String& inName, DebugView& outView)
{
	const cr::String wanted = Canonical(inName);
	if (wanted == "ao")
	{
		outView = DebugView::eAMBIENT_OCCLUSION;
		return true;
	}
	const cr::Array<cr::String>& names = DebugViewNames();
	for (usize i = 0; i < names.size(); ++i)
	{
		if (Canonical(names[i]) == wanted)
		{
			outView = DebugView(i);
			return true;
		}
	}
	return false;
}

} // namespace cr
