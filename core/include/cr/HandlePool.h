#pragma once

#include "cr/Types.h"
#include <cstdint>
#include <vector>

namespace cr
{

// Stores objects of one kind for a render kernel: handle id = index + 1 (0 stays "invalid"),
// freed slots are reused.
template<typename T>
class HandlePool
{
public:
	u32 Add(const T& inItem)
	{
		if (!Free.empty())
		{
			u32 index = Free.back();
			Free.pop_back();
			Items[index] = inItem;
			Alive[index] = true;
			return index + 1;
		}
		Items.push_back(inItem);
		Alive.push_back(true);
		return u32(Items.size());
	}

	T* Get(u32 inId) { return inId && inId <= Items.size() && Alive[inId - 1] ? &Items[inId - 1] : nullptr; }

	void Remove(u32 inId)
	{
		if (!Get(inId))
		{
			return;
		}
		Alive[inId - 1] = false;
		Items[inId - 1] = T{};
		Free.push_back(inId - 1);
	}

	template<typename F>
	void ForEach(F&& inF)
	{
		for (usize i = 0; i < Items.size(); ++i)
		{
			if (Alive[i])
			{
				inF(Items[i]);
			}
		}
	}

	void Clear() { *this = {}; }

private:
	std::vector<T> Items;
	std::vector<bool> Alive;
	std::vector<u32> Free;
};

} // namespace cr
