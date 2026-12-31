
#pragma once

#include "block_pool.hpp"

#include <cstddef>
#include <list>
#include <unordered_map>

namespace crowdserve {
class CacheEvictor {
public:
    CacheEvictor() = default;

    void add(BlockId id);

    void remove(BlockId id);

    [[nodiscard]] bool contains(BlockId id) const;

    BlockId pop_lru();

    [[nodiscard]] std::size_t size() const noexcept;

private:
    std::list<BlockId> lru_;

    using ListIterator = std::list<BlockId>::iterator;
    std::unordered_map<BlockId, ListIterator> positions_;
};

}
