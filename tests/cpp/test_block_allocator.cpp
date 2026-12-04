
#include <gtest/gtest.h>

#include "block_allocator.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace servellm {

// Test-only accessor. Not part of the public API or Python bindings.
class BlockPoolTestAccessor {
public:
    static void set_generation(
        BlockPool& pool,
        BlockId id,
        std::uint32_t generation
    ) {
        pool.generations_.at(id) = generation;
    }

    static void set_ref_count(
        BlockPool& pool,
        BlockId id,
        std::uint32_t count
    ) {
        pool.ref_counts_.at(id) = count;
    }
};

}  // namespace servellm

using namespace servellm;

// --------------------------------------------------
// Test 1: Initial pool state
// --------------------------------------------------

TEST(BlockAllocatorTest, InitialState) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    EXPECT_EQ(pool.capacity(), 5);
    EXPECT_EQ(allocator.free_count(), 5);

    for (BlockId id = 0; id < 5; ++id) {
        EXPECT_FALSE(pool.is_allocated(id));
    }
}

// --------------------------------------------------
// Test 2: Allocate blocks
// --------------------------------------------------

TEST(BlockAllocatorTest, AllocateBlocks) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(3);

    EXPECT_EQ(ids.size(), 3);
    EXPECT_EQ(allocator.free_count(), 2);

    auto sorted_ids = ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());

    EXPECT_TRUE(
        std::adjacent_find(sorted_ids.begin(), sorted_ids.end())
        == sorted_ids.end()
    );

    for (BlockId id : ids) {
        EXPECT_TRUE(pool.is_allocated(id));
    }
}

// --------------------------------------------------
// Test 3: Allocation beyond capacity
// --------------------------------------------------

TEST(BlockAllocatorTest, AllocationBeyondCapacity) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    EXPECT_THROW(
        allocator.allocate(6),
        std::runtime_error
    );

    EXPECT_EQ(allocator.free_count(), 5);

    for (BlockId id = 0; id < 5; ++id) {
        EXPECT_FALSE(pool.is_allocated(id));
    }
}

// --------------------------------------------------
// Test 4: Free allocated blocks
// --------------------------------------------------

TEST(BlockAllocatorTest, FreeBlocks) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(3);

    allocator.free(ids);

    EXPECT_EQ(allocator.free_count(), 5);

    for (BlockId id : ids) {
        EXPECT_FALSE(pool.is_allocated(id));
    }
}

// --------------------------------------------------
// Test 5: Double free
// --------------------------------------------------

TEST(BlockAllocatorTest, DoubleFree) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(1);

    allocator.free(ids);

    EXPECT_THROW(
        allocator.free(ids),
        std::invalid_argument
    );

    EXPECT_EQ(allocator.free_count(), 5);
}

// --------------------------------------------------
// Test 6: Invalid block ID
// --------------------------------------------------

TEST(BlockAllocatorTest, InvalidBlockID) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    EXPECT_THROW(
        allocator.free({100}),
        std::out_of_range
    );

    EXPECT_EQ(allocator.free_count(), 5);
}

// --------------------------------------------------
// Test 7: Duplicate IDs in a free batch
// --------------------------------------------------

TEST(BlockAllocatorTest, DuplicateIDsInFreeBatch) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(2);

    EXPECT_THROW(
        allocator.free({ids[0], ids[0]}),
        std::invalid_argument
    );

    EXPECT_EQ(allocator.free_count(), 3);

    EXPECT_TRUE(pool.is_allocated(ids[0]));
    EXPECT_TRUE(pool.is_allocated(ids[1]));
}

// --------------------------------------------------
// Test 8: Zero-block allocation
// --------------------------------------------------

TEST(BlockAllocatorTest, AllocateZeroBlocks) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(0);

    EXPECT_TRUE(ids.empty());
    EXPECT_EQ(allocator.free_count(), 5);
}

// --------------------------------------------------
// Test 9: BlockPool capacity boundary
// --------------------------------------------------

TEST(BlockPoolTest, RejectsCapacityBeyondBlockIdRange) {
    const std::size_t invalid_capacity =
        static_cast<std::size_t>(
            std::numeric_limits<BlockId>::max()
        ) + 1ULL;

    EXPECT_THROW(
        BlockPool pool(invalid_capacity),
        std::invalid_argument
    );
}

// --------------------------------------------------
// Test 10: Reject block ID equal to capacity
// --------------------------------------------------

TEST(BlockAllocatorTest, RejectsBlockIdEqualToCapacity) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    EXPECT_EQ(allocator.free_count(), 5);

    EXPECT_THROW(
        allocator.free({5}),
        std::out_of_range
    );

    EXPECT_EQ(allocator.free_count(), 5);

    for (BlockId id = 0; id < 5; ++id) {
        EXPECT_FALSE(pool.is_allocated(id));
    }
}

// --------------------------------------------------
// Test 11: Accept last valid block ID
// --------------------------------------------------

TEST(BlockAllocatorTest, AcceptsLastValidBlockId) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    allocator.allocate(1);

    EXPECT_NO_THROW(
        allocator.free({4})
    );

    EXPECT_EQ(allocator.free_count(), 5);
}

// --------------------------------------------------
// Test 12: Generation lifecycle
// --------------------------------------------------

TEST(BlockPoolTest, GenerationTracksAllocationLifecycle) {
    BlockPool pool(1);
    BlockAllocator allocator(pool);

    EXPECT_EQ(pool.generation(0), 0u);

    auto first = allocator.allocate(1);

    ASSERT_EQ(first.size(), 1);
    EXPECT_EQ(first[0], 0u);
    EXPECT_EQ(pool.generation(0), 1u);

    allocator.free(first);
    EXPECT_EQ(pool.generation(0), 1u);

    auto second = allocator.allocate(1);

    ASSERT_EQ(second.size(), 1);
    EXPECT_EQ(second[0], 0u);
    EXPECT_EQ(pool.generation(0), 2u);

    allocator.free(second);
}

// --------------------------------------------------
// Test 13: Generation rejects invalid block ID
// --------------------------------------------------

TEST(BlockPoolTest, GenerationRejectsInvalidBlockId) {
    BlockPool pool(1);

    EXPECT_THROW(
        (void)pool.generation(1),
        std::out_of_range
    );
}

// --------------------------------------------------
// Test 14: Generation overflow preserves allocation
// --------------------------------------------------

TEST(
    BlockAllocatorTest,
    GenerationOverflowPreservesEntireAllocation
) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);

    constexpr std::uint32_t max_generation =
        std::numeric_limits<std::uint32_t>::max();

    const std::vector<BlockId> selected_ids = {2, 1, 0};

    BlockPoolTestAccessor::set_generation(
        pool,
        1,
        max_generation
    );

    const std::size_t free_count_before = allocator.free_count();

    const std::vector<std::uint32_t> generations_before = {
        pool.generation(2),
        pool.generation(1),
        pool.generation(0)
    };

    EXPECT_THROW(
        allocator.allocate(3),
        std::overflow_error
    );

    EXPECT_EQ(allocator.free_count(), free_count_before);

    for (BlockId id : selected_ids) {
        EXPECT_FALSE(pool.is_allocated(id));
    }

    for (std::size_t i = 0; i < selected_ids.size(); ++i) {
        EXPECT_EQ(
            pool.generation(selected_ids[i]),
            generations_before[i]
        );
    }

    BlockPoolTestAccessor::set_generation(pool, 1, 0);

    EXPECT_EQ(allocator.allocate(3), selected_ids);
}

// ==================================================
// M6: REFERENCE COUNTING TESTS
// ==================================================

// --------------------------------------------------
// Test 15: Reference count lifecycle
// --------------------------------------------------

TEST(BlockPoolTest, ReferenceCountLifecycle) {
    BlockPool pool(1);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(1);

    const BlockId id = ids[0];
    const auto generation = pool.generation(id);

    EXPECT_EQ(pool.ref_count(id, generation), 0u);

    pool.incref(id, generation);
    pool.incref(id, generation);

    EXPECT_EQ(pool.ref_count(id, generation), 2u);

    EXPECT_EQ(pool.decref(id, generation), 1u);
    EXPECT_EQ(pool.decref(id, generation), 0u);

    EXPECT_THROW(
        (void)pool.decref(id, generation),
        std::runtime_error
    );

    EXPECT_EQ(pool.ref_count(id, generation), 0u);

    allocator.free(ids);
}

// --------------------------------------------------
// Test 16: Stale generation protection
// --------------------------------------------------

TEST(BlockPoolTest, RejectsStaleGeneration) {
    BlockPool pool(1);
    BlockAllocator allocator(pool);

    auto first = allocator.allocate(1);

    const BlockId id = first[0];
    const auto old_generation = pool.generation(id);

    allocator.free(first);

    auto second = allocator.allocate(1);
    const auto new_generation = pool.generation(id);

    ASSERT_GT(new_generation, old_generation);

    EXPECT_THROW(
        pool.incref(id, old_generation),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.decref(id, old_generation),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.ref_count(id, old_generation),
        std::runtime_error
    );

    EXPECT_EQ(pool.ref_count(id, new_generation), 0u);

    allocator.free(second);
}

// --------------------------------------------------
// Test 17: Reference operations reject unallocated blocks
// --------------------------------------------------

TEST(BlockPoolTest, RejectsReferenceOperationsOnUnallocatedBlock) {
    BlockPool pool(1);

    EXPECT_THROW(
        pool.incref(0, 0),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.decref(0, 0),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.ref_count(0, 0),
        std::runtime_error
    );
}

// --------------------------------------------------
// Test 18: Reference operations reject invalid IDs
// --------------------------------------------------

TEST(BlockPoolTest, RejectsInvalidReferenceBlockId) {
    BlockPool pool(1);

    EXPECT_THROW(
        pool.incref(1, 0),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.decref(1, 0),
        std::runtime_error
    );

    EXPECT_THROW(
        (void)pool.ref_count(1, 0),
        std::runtime_error
    );
}

// --------------------------------------------------
// Test 19: Reference count overflow
// --------------------------------------------------

TEST(BlockPoolTest, ReferenceCountOverflow) {
    BlockPool pool(1);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(1);

    const BlockId id = ids[0];
    const auto generation = pool.generation(id);

    constexpr std::uint32_t max_ref_count =
        std::numeric_limits<std::uint32_t>::max();

    BlockPoolTestAccessor::set_ref_count(
        pool,
        id,
        max_ref_count
    );

    EXPECT_THROW(
        pool.incref(id, generation),
        std::runtime_error
    );

    EXPECT_EQ(
        pool.ref_count(id, generation),
        max_ref_count
    );

    // Restore state for cleanup.
    BlockPoolTestAccessor::set_ref_count(pool, id, 0);
    allocator.free(ids);
}

// --------------------------------------------------
// Test 20: Allocator cannot free referenced blocks
// --------------------------------------------------

TEST(BlockAllocatorTest, CannotFreeReferencedBlocks) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);

    auto ids = allocator.allocate(2);

    const auto generation0 = pool.generation(ids[0]);
    const auto generation1 = pool.generation(ids[1]);

    pool.incref(ids[0], generation0);

    const auto free_before = allocator.free_count();

    EXPECT_THROW(
        allocator.free(ids),
        std::runtime_error
    );

    // Neither block may have been freed.
    EXPECT_EQ(allocator.free_count(), free_before);

    EXPECT_TRUE(pool.is_allocated(ids[0]));
    EXPECT_TRUE(pool.is_allocated(ids[1]));

    EXPECT_EQ(pool.ref_count(ids[0], generation0), 1u);
    EXPECT_EQ(pool.ref_count(ids[1], generation1), 0u);

    // Releasing the reference allows the entire batch to be freed.
    EXPECT_EQ(pool.decref(ids[0], generation0), 0u);

    EXPECT_NO_THROW(
        allocator.free(ids)
    );

    EXPECT_EQ(allocator.free_count(), 2u);

    EXPECT_FALSE(pool.is_allocated(ids[0]));
    EXPECT_FALSE(pool.is_allocated(ids[1]));
}
