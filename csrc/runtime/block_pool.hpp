
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace servellm {

using BlockId = std::uint32_t;

class BlockAllocator;
class BlockPoolTestAccessor;

class BlockPool {
private:
    static std::size_t checked_capacity(std::size_t num_blocks) {
        if (num_blocks > std::numeric_limits<BlockId>::max()) {
            throw std::invalid_argument(
                "Block pool capacity exceeds BlockId range"
            );
        }

        return num_blocks;
    }

public:
    explicit BlockPool(std::size_t num_blocks)
        : capacity_(checked_capacity(num_blocks)),
          allocated_(capacity_, 0),
          ref_counts_(capacity_, 0),
          generations_(capacity_, 0) {

        free_blocks_.reserve(capacity_);

        for (std::size_t i = 0; i < capacity_; i++) {
            free_blocks_.push_back(static_cast<BlockId>(i));
        }
    }

    [[nodiscard]] std::size_t capacity() const noexcept {
        return capacity_;
    }

    [[nodiscard]] std::size_t free_count() const noexcept {
        return free_blocks_.size();
    }

    [[nodiscard]] bool is_allocated(BlockId id) const {
        if (id >= capacity_) {
            throw std::out_of_range("Invalid Block ID");
        }

        return allocated_[id] != 0;
    }

    [[nodiscard]] std::uint32_t generation(BlockId id) const {
        if (id >= capacity_) {
            throw std::out_of_range("Invalid block!");
        }

        return generations_[id];
    }

    void incref(BlockId id, std::uint32_t expected_generation) {
        if (id >= capacity_) {
            throw std::runtime_error("Invalid Block ID");
        }

        if (allocated_[id] == 0) {
            throw std::runtime_error("Cannot reference an unallocated block");
        }

        if (generations_[id] != expected_generation) {
            throw std::runtime_error("Stale block generation");
        }

        if (ref_counts_[id] == std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Block reference count overflow");
        }

        ++ref_counts_[id];
    }

    [[nodiscard]] std::uint32_t decref(
        BlockId id,
        std::uint32_t expected_generation
    ) {
        if (id >= capacity_) {
            throw std::runtime_error("Invalid Block ID");
        }

        if (allocated_[id] == 0) {
            throw std::runtime_error("Cannot dereference an unallocated block");
        }

        if (generations_[id] != expected_generation) {
            throw std::runtime_error("Stale block generation");
        }

        if (ref_counts_[id] == 0) {
            throw std::runtime_error("Block reference count is already zero");
        }

        return --ref_counts_[id];
    }

    [[nodiscard]] std::uint32_t ref_count(
        BlockId id,
        std::uint32_t expected_generation
    ) const {
        if (id >= capacity_) {
            throw std::runtime_error("Invalid Block ID");
        }

        if (allocated_[id] == 0) {
            throw std::runtime_error("Block is not allocated");
        }

        if (generations_[id] != expected_generation) {
            throw std::runtime_error("Stale block generation");
        }

        return ref_counts_[id];
    }

private:
    friend class BlockAllocator;
    friend class BlockPoolTestAccessor;

    std::size_t capacity_;

    // Stores IDs of currently free physical blocks.
    std::vector<BlockId> free_blocks_;

    // 0 = free, 1 = allocated.
    std::vector<std::uint8_t> allocated_;

    // Number of active request references to each block.
    std::vector<std::uint32_t> ref_counts_;

    // Incremented every time a physical block is allocated.
    std::vector<std::uint32_t> generations_;
};

}  // namespace servellm
