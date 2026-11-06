#include <gtest/gtest.h>

#include "block_allocator.hpp"

#include <algorithm>
#include <vector>
#include <limits>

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

    // Every returned ID must be unique.
    auto sorted_ids = ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());

    EXPECT_TRUE(
        std::adjacent_find(sorted_ids.begin(), sorted_ids.end())
        == sorted_ids.end()
    );

    // Every returned block must be marked allocated.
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

    // Failed allocation must not mutate state.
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

    // Neither block should have been freed.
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

TEST(BlockPoolTest, RejectsCapacityBeyondBlockIdRange) {
    const std::size_t invalid_capacity =
        static_cast<std::size_t>(
            std::numeric_limits<servellm::BlockId>::max()
        ) + 2ULL;

    EXPECT_THROW(
        servellm::BlockPool pool(invalid_capacity),
        std::invalid_argument
    );
}

TEST(BlockAllocatorTest, RejectsBlockIdEqualToCapacity) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    EXPECT_EQ(allocator.free_count(), 5);

    EXPECT_THROW(
        allocator.free({5}),
        std::out_of_range
    );

    // The failed operation must not mutate the pool.
    EXPECT_EQ(allocator.free_count(), 5);

    for (BlockId id = 0; id < 5; ++id) {
        EXPECT_FALSE(pool.is_allocated(id));
    }
}

TEST(BlockAllocatorTest, AcceptsLastValidBlockId) {
    BlockPool pool(5);
    BlockAllocator allocator(pool);

    // ID 4 is the last valid ID.
    allocator.allocate(1);

    EXPECT_NO_THROW(
        allocator.free({4})
    );

    EXPECT_EQ(allocator.free_count(), 5);
}