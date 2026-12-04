
#include "block_allocator.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace servellm {

BlockAllocator::BlockAllocator(BlockPool& pool) : pool_(pool) {}

std::vector<BlockId> BlockAllocator::allocate(std::size_t count) {
    // Phase 1: Check whether enough blocks are available.
    if (count > pool_.free_blocks_.size()) {
        throw std::runtime_error("Insufficient free blocks!!");
    }

    // Phase 2: Preflight every block that this allocation would select.
    // The free list is LIFO, so selection starts at the back.
    constexpr std::uint32_t max_generation =
        std::numeric_limits<std::uint32_t>::max();

    for (std::size_t i = 0; i < count; ++i) {
        const BlockId id =
            pool_.free_blocks_[pool_.free_blocks_.size() - 1 - i];

        if (pool_.generations_[id] == max_generation) {
            throw std::overflow_error(
                "Block generation counter would overflow"
            );
        }
    }

    // Prepare result storage before modifying the pool.
    std::vector<BlockId> result;
    result.reserve(count);

    // Phase 3: All selected blocks passed preflight.
    // It is now safe to mutate the pool.
    for (std::size_t i = 0; i < count; ++i) {
        const BlockId id = pool_.free_blocks_.back();
        pool_.free_blocks_.pop_back();

        pool_.allocated_[id] = 1;
        ++pool_.generations_[id];

        result.push_back(id);
    }

    return result;
}


void BlockAllocator::free(const std::vector<BlockId>& block_ids) {
    // Phase 1: Validate the entire batch.
    for (std::size_t i = 0; i < block_ids.size(); ++i) {
        const BlockId id = block_ids[i];

        if (id >= pool_.capacity_) {
            throw std::out_of_range("Invalid Block ID");
        }

        if (pool_.allocated_[id] == 0) {
            throw std::invalid_argument("Block is already free!");
        }

        for (std::size_t j = 0; j < i; ++j) {
            if (block_ids[j] == id) {
                throw std::invalid_argument("Duplicate Block ID");
            }
        }
    }

    // Phase 2: No block can be freed while referenced.
    for (BlockId id : block_ids) {
        if (pool_.ref_counts_[id] != 0) {
            throw std::runtime_error(
                "Cannot free a block with active references"
            );
        }
    }

    // Phase 3: Mutate only after all validation succeeds.
    pool_.free_blocks_.reserve(
        pool_.free_blocks_.size() + block_ids.size()
    );

    for (BlockId id : block_ids) {
        pool_.allocated_[id] = 0;
        pool_.free_blocks_.push_back(id);
    }
}


std::size_t BlockAllocator::free_count() const noexcept {
    return pool_.free_blocks_.size();
}

}  // namespace servell
