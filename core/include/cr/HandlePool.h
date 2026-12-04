#pragma once

#include <cstdint>
#include <vector>

namespace cr {

// Stores objects of one kind for a render kernel: handle id = index + 1 (0 stays "invalid"),
// freed slots are reused.
template <typename T>
class HandlePool {
public:
    uint32_t Add(const T& item)
    {
        if (!m_free.empty()) {
            uint32_t index = m_free.back();
            m_free.pop_back();
            m_items[index] = item;
            m_alive[index] = true;
            return index + 1;
        }
        m_items.push_back(item);
        m_alive.push_back(true);
        return uint32_t(m_items.size());
    }

    T* Get(uint32_t id) { return id && id <= m_items.size() && m_alive[id - 1] ? &m_items[id - 1] : nullptr; }

    void Remove(uint32_t id)
    {
        if (!Get(id)) return;
        m_alive[id - 1] = false;
        m_items[id - 1] = T{};
        m_free.push_back(id - 1);
    }

    template <typename F>
    void ForEach(F&& f)
    {
        for (size_t i = 0; i < m_items.size(); ++i)
            if (m_alive[i]) f(m_items[i]);
    }

    void Clear() { *this = {}; }

private:
    std::vector<T> m_items;
    std::vector<bool> m_alive;
    std::vector<uint32_t> m_free;
};

} // namespace cr
