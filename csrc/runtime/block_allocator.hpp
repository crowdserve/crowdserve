#pragma once

#include "block_pool.hpp"

#include <cstddef>
#include <vector>

namespace crowdserve {
class BlockAllocator {
public:

    explicit BlockAllocator(BlockPool& pool);

    std::vector<BlockId> allocate(std::size_t count);

    void free(const std::vector<BlockId>& block_ids);

    [[nodiscard]] std::size_t free_count() const noexcept;
private:
    BlockPool& pool_;
};

}