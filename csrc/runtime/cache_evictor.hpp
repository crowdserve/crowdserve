
#pragma once

#include "block_pool.hpp"

#include <cstddef>
#include <list>
#include <unordered_map>

namespace servellm {

class CacheEvictor {
public:
    CacheEvictor() = default;

    // Insert a cached, unreferenced block at the MRU end.
    void add(BlockId id);

    // Remove a block from the LRU.
    void remove(BlockId id);

    // Check whether a block is currently cached and evictable.
    [[nodiscard]] bool contains(BlockId id) const;

    // Remove and return the least-recently-used block.
    BlockId pop_lru();

    [[nodiscard]] std::size_t size() const noexcept;

private:
    // Front = LRU, back = MRU.
    std::list<BlockId> lru_;

    // Physical block ID -> corresponding list node.
    using ListIterator = std::list<BlockId>::iterator;
    std::unordered_map<BlockId, ListIterator> positions_;
};

}  // namespace servellm
