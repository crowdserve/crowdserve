#pragma once

#include "block_pool.hpp"

#include <cstddef>
#include <vector>

namespace servellm {


class BlockAllocator {
public:

    explicit BlockAllocator(BlockPool& pool);

    // Returns the allocated physical block IDs.
    // Throws if insufficient blocks are available.
    std::vector<BlockId> allocate(std::size_t count);

    // Releases a collection of physical block IDs.
    void free(const std::vector<BlockId>& block_ids);

    [[nodiscard]] std::size_t free_count() const noexcept;
private:
    BlockPool& pool_;
};




} // namespace servellm