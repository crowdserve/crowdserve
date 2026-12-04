
#include "cache_evictor.hpp"

#include <iterator>
#include <stdexcept>

namespace servellm {

void CacheEvictor::add(BlockId id) {
    // Reject duplicate entries before changing the list.
    if (positions_.find(id) != positions_.end()) {
        throw std::runtime_error(
            "Block is already present in CacheEvictor"
        );
    }

    // New cached blocks are most recently used.
    lru_.push_back(id);
    const auto node = std::prev(lru_.end());

    // Keep the list unchanged if map insertion fails.
    bool inserted = false;

    try {
        inserted = positions_.emplace(id, node).second;
    } catch (...) {
        lru_.erase(node);
        throw;
    }

    if (!inserted) {
        lru_.erase(node);
        throw std::runtime_error(
            "Block is already present in CacheEvictor"
        );
    }
}

void CacheEvictor::remove(BlockId id) {
    const auto it = positions_.find(id);

    if (it == positions_.end()) {
        throw std::runtime_error(
            "Block is not present in CacheEvictor"
        );
    }

    // Both structures must be updated.
    lru_.erase(it->second);
    positions_.erase(it);
}

bool CacheEvictor::contains(BlockId id) const {
    return positions_.find(id) != positions_.end();
}

BlockId CacheEvictor::pop_lru() {
    if (lru_.empty()) {
        throw std::runtime_error(
            "Cannot evict from an empty CacheEvictor"
        );
    }

    // The front contains the least-recently-used block.
    const BlockId victim = lru_.front();

    positions_.erase(victim);
    lru_.pop_front();

    return victim;
}

std::size_t CacheEvictor::size() const noexcept {
    return lru_.size();
}

}  // namespace servellm
