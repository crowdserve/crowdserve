
#include "cache_evictor.hpp"

#include <iterator>
#include <stdexcept>

namespace crowdserve {
void CacheEvictor::add(BlockId id) {
    if (positions_.find(id) != positions_.end()) {
        throw std::runtime_error(
            "Block is already present in CacheEvictor"
        );
    }

    lru_.push_back(id);
    const auto node = std::prev(lru_.end());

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

    const BlockId victim = lru_.front();

    positions_.erase(victim);
    lru_.pop_front();

    return victim;
}

std::size_t CacheEvictor::size() const noexcept {
    return lru_.size();
}

}
