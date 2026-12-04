
#include <gtest/gtest.h>

#include "cache_evictor.hpp"

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

using namespace servellm;

// --------------------------------------------------
// Test 1: Initial state
// --------------------------------------------------

TEST(CacheEvictorTest, StartsEmpty) {
    CacheEvictor evictor;

    EXPECT_EQ(evictor.size(), 0u);
    EXPECT_FALSE(evictor.contains(10));
}

// --------------------------------------------------
// Test 2: Add and contains
// --------------------------------------------------

TEST(CacheEvictorTest, AddAndContains) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);
    evictor.add(30);

    EXPECT_EQ(evictor.size(), 3u);

    EXPECT_TRUE(evictor.contains(10));
    EXPECT_TRUE(evictor.contains(20));
    EXPECT_TRUE(evictor.contains(30));
    EXPECT_FALSE(evictor.contains(40));
}

// --------------------------------------------------
// Test 3: Duplicate add
// --------------------------------------------------

TEST(CacheEvictorTest, DuplicateAddThrowsWithoutMutation) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);

    EXPECT_THROW(
        evictor.add(10),
        std::runtime_error
    );

    EXPECT_EQ(evictor.size(), 2u);
    EXPECT_TRUE(evictor.contains(10));
    EXPECT_TRUE(evictor.contains(20));

    EXPECT_EQ(evictor.pop_lru(), 10u);
    EXPECT_EQ(evictor.pop_lru(), 20u);
}

// --------------------------------------------------
// Test 4: Remove an existing block
// --------------------------------------------------

TEST(CacheEvictorTest, RemoveExistingBlock) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);
    evictor.add(30);

    evictor.remove(20);

    EXPECT_EQ(evictor.size(), 2u);

    EXPECT_TRUE(evictor.contains(10));
    EXPECT_FALSE(evictor.contains(20));
    EXPECT_TRUE(evictor.contains(30));

    EXPECT_EQ(evictor.pop_lru(), 10u);
    EXPECT_EQ(evictor.pop_lru(), 30u);
}

// --------------------------------------------------
// Test 5: Remove an absent block
// --------------------------------------------------

TEST(CacheEvictorTest, RemoveMissingBlockThrowsWithoutMutation) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);

    EXPECT_THROW(
        evictor.remove(30),
        std::runtime_error
    );

    EXPECT_EQ(evictor.size(), 2u);
    EXPECT_TRUE(evictor.contains(10));
    EXPECT_TRUE(evictor.contains(20));

    EXPECT_EQ(evictor.pop_lru(), 10u);
    EXPECT_EQ(evictor.pop_lru(), 20u);
}

// --------------------------------------------------
// Test 6: Pop least-recently-used block
// --------------------------------------------------

TEST(CacheEvictorTest, PopLruReturnsOldestBlock) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);
    evictor.add(30);

    EXPECT_EQ(evictor.pop_lru(), 10u);

    EXPECT_EQ(evictor.size(), 2u);

    EXPECT_FALSE(evictor.contains(10));
    EXPECT_TRUE(evictor.contains(20));
    EXPECT_TRUE(evictor.contains(30));

    EXPECT_EQ(evictor.pop_lru(), 20u);
    EXPECT_EQ(evictor.pop_lru(), 30u);

    EXPECT_EQ(evictor.size(), 0u);
}

// --------------------------------------------------
// Test 7: Pop from empty evictor
// --------------------------------------------------

TEST(CacheEvictorTest, PopEmptyThrowsWithoutMutation) {
    CacheEvictor evictor;

    EXPECT_THROW(
        evictor.pop_lru(),
        std::runtime_error
    );

    EXPECT_EQ(evictor.size(), 0u);
}

// --------------------------------------------------
// Test 8: Remove and re-add changes recency
// --------------------------------------------------

TEST(CacheEvictorTest, RemoveAndReaddMovesBlockToMru) {
    CacheEvictor evictor;

    evictor.add(10);
    evictor.add(20);
    evictor.add(30);

    evictor.remove(10);
    evictor.add(10);

    // Order is now 20 -> 30 -> 10.
    EXPECT_EQ(evictor.pop_lru(), 20u);
    EXPECT_EQ(evictor.pop_lru(), 30u);
    EXPECT_EQ(evictor.pop_lru(), 10u);
}

// --------------------------------------------------
// Test 9: Randomized operations against an LRU model
// --------------------------------------------------

TEST(CacheEvictorTest, RandomizedOperationsMatchLruModel) {
    constexpr std::uint32_t num_blocks = 32;
    constexpr int num_operations = 200;

    for (std::uint32_t seed = 0; seed < 10; ++seed) {
        CacheEvictor evictor;
        std::vector<BlockId> model;

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> action_dist(0, 3);
        std::uniform_int_distribution<BlockId>(
            0,
            num_blocks - 1
        );

        for (int operation = 0; operation < num_operations; ++operation) {
            const int action = action_dist(rng);
            const BlockId id = std::uniform_int_distribution<BlockId>(
                0,
                num_blocks - 1
            )(rng);

            auto it = std::find(model.begin(), model.end(), id);

            if (action == 0) {
                // Add.
                if (it != model.end()) {
                    EXPECT_THROW(
                        evictor.add(id),
                        std::runtime_error
                    );
                } else {
                    evictor.add(id);
                    model.push_back(id);
                }
            } else if (action == 1) {
                // Remove.
                if (it == model.end()) {
                    EXPECT_THROW(
                        evictor.remove(id),
                        std::runtime_error
                    );
                } else {
                    evictor.remove(id);
                    model.erase(it);
                }
            } else if (action == 2) {
                // Pop LRU.
                if (model.empty()) {
                    EXPECT_THROW(
                        evictor.pop_lru(),
                        std::runtime_error
                    );
                } else {
                    EXPECT_EQ(evictor.pop_lru(), model.front());
                    model.erase(model.begin());
                }
            } else {
                // Contains.
                EXPECT_EQ(
                    evictor.contains(id),
                    std::find(model.begin(), model.end(), id) != model.end()
                );
            }

            // Check the entire state after every operation.
            EXPECT_EQ(evictor.size(), model.size());

            for (BlockId block_id = 0; block_id < num_blocks; ++block_id) {
                EXPECT_EQ(
                    evictor.contains(block_id),
                    std::find(model.begin(), model.end(), block_id)
                        != model.end()
                );
            }
        }
    }
}
