#include <gtest/gtest.h>

#include "block_allocator.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace servellm {

// Test-only accessor. Never exposed through the public API or pybind11.
class PrefixCacheTestAccessor {
public:
    using EntrySnapshot = std::tuple<
        BlockId,
        std::array<std::int32_t, 16>,
        BlockId,
        std::uint32_t
    >;

    using BucketSnapshot =
        std::map<std::uint64_t, std::vector<EntrySnapshot>>;

    static BucketSnapshot snapshot_buckets(const PrefixCache& cache) {
        BucketSnapshot snapshot;

        for (const auto& [hash, bucket] : cache.buckets_) {
            auto& entries = snapshot[hash];

            for (const auto& entry : bucket) {
                entries.emplace_back(
                    entry.block_id,
                    entry.token_ids,
                    entry.parent_block_id,
                    entry.parent_generation
                );
            }
        }

        return snapshot;
    }

    static std::vector<std::optional<std::uint64_t>>
    snapshot_metadata(const PrefixCache& cache) {
        return cache.metadata_;
    }

    static std::size_t bucket_size(
        const PrefixCache& cache,
        std::uint64_t hash
    ) {
        const auto it = cache.buckets_.find(hash);

        if (it == cache.buckets_.end()) {
            return 0;
        }

        return it->second.size();
    }

    static bool has_metadata(
        const PrefixCache& cache,
        BlockId block_id
    ) {
        return cache.metadata_.at(block_id).has_value();
    }

    // Injects a synthetic entry into a chosen hash bucket.
    // This lets tests force a collision without changing production hashing.
    static void inject_collision_entry(
        PrefixCache& cache,
        std::uint64_t hash,
        BlockId block_id,
        const std::vector<std::int32_t>& token_ids,
        BlockId parent_block_id,
        std::uint32_t parent_generation
    ) {
        std::array<std::int32_t, 16> tokens{};

        for (std::size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = token_ids.at(i);
        }

        cache.buckets_[hash].push_back(
            PrefixCache::Entry{
                block_id,
                tokens,
                parent_block_id,
                parent_generation
            }
        );

        cache.metadata_.at(block_id) = hash;
    }
};

}  // namespace servellm

using namespace servellm;

namespace {

constexpr BlockId kRootParentId = 0xFFFFFFFF;

std::uint64_t test_namespace_hash() {
    return PrefixCache::namespace_hash(
        "test-model",
        "main",
        "float32",
        16
    );
}

std::vector<std::int32_t> make_tokens(std::int32_t start) {
    std::vector<std::int32_t> tokens(16);

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = start + static_cast<std::int32_t>(i);
    }

    return tokens;
}

std::vector<std::int32_t> concatenate(
    const std::vector<std::int32_t>& first,
    const std::vector<std::int32_t>& second
) {
    std::vector<std::int32_t> result = first;
    result.insert(result.end(), second.begin(), second.end());
    return result;
}

template <typename Exception, typename Operation>
void expect_failure_preserves_state(
    PrefixCache& cache,
    Operation&& operation
) {
    const auto buckets_before =
        PrefixCacheTestAccessor::snapshot_buckets(cache);

    const auto metadata_before =
        PrefixCacheTestAccessor::snapshot_metadata(cache);

    EXPECT_THROW(operation(), Exception);

    EXPECT_EQ(
        PrefixCacheTestAccessor::snapshot_buckets(cache),
        buckets_before
    );

    EXPECT_EQ(
        PrefixCacheTestAccessor::snapshot_metadata(cache),
        metadata_before
    );
}

}  // namespace

// --------------------------------------------------
// Existing hashing tests
// --------------------------------------------------

TEST(PrefixCacheTest, NamespaceHashMatchesKnownVector) {
    const auto hash = PrefixCache::namespace_hash(
        "test-model",
        "main",
        "float32",
        16
    );

    EXPECT_EQ(hash, 0x56a9cb1ecfef88a4ULL);
}

TEST(PrefixCacheTest, OneBlockHashMatchesKnownVector) {
    BlockPool pool(1);

    PrefixCache cache(pool, test_namespace_hash());

    std::vector<std::int32_t> tokens(16);

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(i);
    }

    const auto hashes = cache.block_hashes(tokens);

    ASSERT_EQ(hashes.size(), 1);
    EXPECT_EQ(hashes[0], 0x2fbad70cb03e6ddfULL);
}

TEST(PrefixCacheTest, PartialBlocksAreIgnored) {
    BlockPool pool(1);
    PrefixCache cache(pool, test_namespace_hash());

    std::vector<std::int32_t> tokens(37, 1);

    const auto hashes = cache.block_hashes(tokens);

    EXPECT_EQ(hashes.size(), 2);
}

TEST(PrefixCacheTest, IncompleteBlockProducesNoHash) {
    BlockPool pool(1);
    PrefixCache cache(pool, test_namespace_hash());

    std::vector<std::int32_t> tokens(15, 1);

    EXPECT_TRUE(cache.block_hashes(tokens).empty());
}

// --------------------------------------------------
// Registration and lookup
// --------------------------------------------------

TEST(PrefixCacheTest, RegisterRootBlockAndMatch) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const BlockId block_id = ids[0];

    const auto tokens = make_tokens(0);

    EXPECT_TRUE(
        cache.register_block(
            block_id,
            kRootParentId,
            0,
            tokens
        )
    );

    EXPECT_EQ(cache.num_entries(), 1);
    EXPECT_EQ(cache.match(tokens), ids);
}

TEST(PrefixCacheTest, RegisterAndMatchTwoBlockChain) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);

    const BlockId parent_id = ids[0];
    const BlockId child_id = ids[1];

    const auto parent_tokens = make_tokens(0);
    const auto child_tokens = make_tokens(100);
    const auto prompt = concatenate(parent_tokens, child_tokens);

    ASSERT_TRUE(
        cache.register_block(
            parent_id,
            kRootParentId,
            0,
            parent_tokens
        )
    );

    ASSERT_TRUE(
        cache.register_block(
            child_id,
            parent_id,
            pool.generation(parent_id),
            child_tokens
        )
    );

    EXPECT_EQ(cache.num_entries(), 2);
    EXPECT_EQ(cache.match(prompt), ids);
}

TEST(PrefixCacheTest, MatchStopsAtFirstMissingBlock) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);

    const auto first_tokens = make_tokens(0);
    const auto second_tokens = make_tokens(100);

    ASSERT_TRUE(
        cache.register_block(
            ids[0],
            kRootParentId,
            0,
            first_tokens
        )
    );

    const auto prompt = concatenate(first_tokens, second_tokens);

    EXPECT_EQ(
        cache.match(prompt),
        std::vector<BlockId>{ids[0]}
    );
}

TEST(PrefixCacheTest, DifferentNamespacesNeverMatch) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);

    const auto ids = allocator.allocate(1);

    PrefixCache cache_a(
        pool,
        PrefixCache::namespace_hash(
            "model-A", "main", "float32", 16
        )
    );

    PrefixCache cache_b(
        pool,
        PrefixCache::namespace_hash(
            "model-B", "main", "float32", 16
        )
    );

    const auto tokens = make_tokens(0);

    ASSERT_TRUE(
        cache_a.register_block(
            ids[0], kRootParentId, 0, tokens
        )
    );

    EXPECT_TRUE(cache_b.match(tokens).empty());
}

// --------------------------------------------------
// Collision handling
// --------------------------------------------------

TEST(PrefixCacheTest, ForcedHashCollisionNeverReturnsWrongBlock) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(3);

    const auto wrong_tokens = make_tokens(0);
    const auto requested_tokens = make_tokens(100);

    const auto requested_hash =
        cache.block_hashes(requested_tokens)[0];

    // Put a wrong-token candidate into the requested hash bucket.
    PrefixCacheTestAccessor::inject_collision_entry(
        cache,
        requested_hash,
        ids[0],
        wrong_tokens,
        kRootParentId,
        0
    );

    // Register the correct block under the same hash.
    ASSERT_TRUE(
        cache.register_block(
            ids[2],
            kRootParentId,
            0,
            requested_tokens
        )
    );

    EXPECT_EQ(
        PrefixCacheTestAccessor::bucket_size(
            cache,
            requested_hash
        ),
        2
    );

    EXPECT_EQ(cache.num_entries(), 2);

    // Lookup must skip the wrong candidate and return the correct block.
    EXPECT_EQ(
        cache.match(requested_tokens),
        std::vector<BlockId>{ids[2]}
    );
}

TEST(PrefixCacheTest, MatchRejectsWrongParentBlockId) {
    BlockPool pool(4);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(4);

    const auto parent_tokens = make_tokens(0);
    const auto child_tokens = make_tokens(100);
    const auto prompt = concatenate(parent_tokens, child_tokens);

    const BlockId correct_parent_id = ids[0];
    const BlockId wrong_parent_id = ids[1];
    const BlockId candidate_child_id = ids[2];

    ASSERT_TRUE(
        cache.register_block(
            correct_parent_id,
            kRootParentId,
            0,
            parent_tokens
        )
    );

    const auto child_hash = cache.block_hashes(prompt)[1];

    // Same tokens and hash, but the parent physical ID is wrong.
    PrefixCacheTestAccessor::inject_collision_entry(
        cache,
        child_hash,
        candidate_child_id,
        child_tokens,
        wrong_parent_id,
        pool.generation(wrong_parent_id)
    );

    EXPECT_EQ(
        cache.match(prompt),
        std::vector<BlockId>{correct_parent_id}
    );
}

TEST(PrefixCacheTest, MatchRejectsWrongParentGeneration) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(3);

    const auto parent_tokens = make_tokens(0);
    const auto child_tokens = make_tokens(100);
    const auto prompt = concatenate(parent_tokens, child_tokens);

    const BlockId parent_id = ids[0];
    const BlockId candidate_child_id = ids[1];

    ASSERT_TRUE(
        cache.register_block(
            parent_id,
            kRootParentId,
            0,
            parent_tokens
        )
    );

    const auto child_hash = cache.block_hashes(prompt)[1];

    // Correct parent ID and tokens, but stale generation.
    PrefixCacheTestAccessor::inject_collision_entry(
        cache,
        child_hash,
        candidate_child_id,
        child_tokens,
        parent_id,
        pool.generation(parent_id) + 1
    );

    EXPECT_EQ(
        cache.match(prompt),
        std::vector<BlockId>{parent_id}
    );
}

// --------------------------------------------------
// Duplicate registration
// --------------------------------------------------

TEST(PrefixCacheTest, IdenticalRegistrationReturnsFalseWithoutMutation) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);
    const auto tokens = make_tokens(0);

    ASSERT_TRUE(
        cache.register_block(
            ids[0], kRootParentId, 0, tokens
        )
    );

    const auto buckets_before =
        PrefixCacheTestAccessor::snapshot_buckets(cache);

    const auto metadata_before =
        PrefixCacheTestAccessor::snapshot_metadata(cache);

    EXPECT_FALSE(
        cache.register_block(
            ids[1], kRootParentId, 0, tokens
        )
    );

    EXPECT_EQ(
        PrefixCacheTestAccessor::snapshot_buckets(cache),
        buckets_before
    );

    EXPECT_EQ(
        PrefixCacheTestAccessor::snapshot_metadata(cache),
        metadata_before
    );

    EXPECT_FALSE(
        PrefixCacheTestAccessor::has_metadata(cache, ids[1])
    );

    EXPECT_EQ(cache.num_entries(), 1);
}

// --------------------------------------------------
// Registration validation order and atomicity
// --------------------------------------------------

TEST(PrefixCacheTest, InvalidChildIdTakesPrecedenceOverWrongTokenCount) {
    BlockPool pool(2);
    PrefixCache cache(pool, test_namespace_hash());

    const auto wrong_tokens = std::vector<std::int32_t>(15, 1);

    expect_failure_preserves_state<std::out_of_range>(
        cache,
        [&] {
            cache.register_block(
                static_cast<BlockId>(pool.capacity()),
                kRootParentId,
                0,
                wrong_tokens
            );
        }
    );
}

TEST(PrefixCacheTest, InvalidParentIdTakesPrecedenceOverWrongTokenCount) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto wrong_tokens = std::vector<std::int32_t>(15, 1);

    expect_failure_preserves_state<std::out_of_range>(
        cache,
        [&] {
            cache.register_block(
                ids[0],
                static_cast<BlockId>(pool.capacity()),
                0,
                wrong_tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsWrongTokenCount) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto wrong_tokens = std::vector<std::int32_t>(15, 1);

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                ids[0], kRootParentId, 0, wrong_tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsUnallocatedChild) {
    BlockPool pool(2);
    PrefixCache cache(pool, test_namespace_hash());

    const auto tokens = make_tokens(0);

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                0, kRootParentId, 0, tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsAlreadyRegisteredChild) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto tokens = make_tokens(0);

    ASSERT_TRUE(
        cache.register_block(
            ids[0], kRootParentId, 0, tokens
        )
    );

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                ids[0], kRootParentId, 0, tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsRootWithNonzeroGeneration) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto tokens = make_tokens(0);

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                ids[0], kRootParentId, 1, tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsMissingParent) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);
    const auto tokens = make_tokens(0);

    // Parent is allocated but has not been registered.
    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                ids[1],
                ids[0],
                pool.generation(ids[0]),
                tokens
            );
        }
    );
}

TEST(PrefixCacheTest, RejectsStaleParentGeneration) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);

    const auto parent_tokens = make_tokens(0);
    const auto child_tokens = make_tokens(100);

    ASSERT_TRUE(
        cache.register_block(
            ids[0],
            kRootParentId,
            0,
            parent_tokens
        )
    );

    const std::uint32_t stale_generation =
        pool.generation(ids[0]) + 1;

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.register_block(
                ids[1],
                ids[0],
                stale_generation,
                child_tokens
            );
        }
    );
}

// --------------------------------------------------
// Unregistration
// --------------------------------------------------

TEST(PrefixCacheTest, UnregisterRemovesEntryAndClearsMetadata) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto tokens = make_tokens(0);
    const auto hash = cache.block_hashes(tokens)[0];

    ASSERT_TRUE(
        cache.register_block(
            ids[0], kRootParentId, 0, tokens
        )
    );

    ASSERT_TRUE(
        PrefixCacheTestAccessor::has_metadata(cache, ids[0])
    );

    cache.unregister_block(ids[0]);

    EXPECT_EQ(cache.num_entries(), 0);
    EXPECT_FALSE(
        PrefixCacheTestAccessor::has_metadata(cache, ids[0])
    );

    EXPECT_EQ(
        PrefixCacheTestAccessor::bucket_size(cache, hash),
        0
    );

    EXPECT_TRUE(cache.match(tokens).empty());
}

TEST(PrefixCacheTest, UnregisterOneCollisionEntryKeepsOtherEntry) {
    BlockPool pool(3);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(3);

    const auto wrong_tokens = make_tokens(0);
    const auto requested_tokens = make_tokens(100);

    const auto requested_hash =
        cache.block_hashes(requested_tokens)[0];

    PrefixCacheTestAccessor::inject_collision_entry(
        cache,
        requested_hash,
        ids[0],
        wrong_tokens,
        kRootParentId,
        0
    );

    ASSERT_TRUE(
        cache.register_block(
            ids[2],
            kRootParentId,
            0,
            requested_tokens
        )
    );

    ASSERT_EQ(
        PrefixCacheTestAccessor::bucket_size(
            cache,
            requested_hash
        ),
        2
    );

    cache.unregister_block(ids[0]);

    EXPECT_EQ(cache.num_entries(), 1);
    EXPECT_EQ(
        PrefixCacheTestAccessor::bucket_size(
            cache,
            requested_hash
        ),
        1
    );

    EXPECT_FALSE(
        PrefixCacheTestAccessor::has_metadata(cache, ids[0])
    );

    EXPECT_EQ(
        cache.match(requested_tokens),
        std::vector<BlockId>{ids[2]}
    );

    cache.unregister_block(ids[2]);

    EXPECT_EQ(cache.num_entries(), 0);
    EXPECT_EQ(
        PrefixCacheTestAccessor::bucket_size(
            cache,
            requested_hash
        ),
        0
    );
}

TEST(PrefixCacheTest, UnregisterChildBeforeParent) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(2);

    const auto parent_tokens = make_tokens(0);
    const auto child_tokens = make_tokens(100);

    ASSERT_TRUE(
        cache.register_block(
            ids[0],
            kRootParentId,
            0,
            parent_tokens
        )
    );

    ASSERT_TRUE(
        cache.register_block(
            ids[1],
            ids[0],
            pool.generation(ids[0]),
            child_tokens
        )
    );

    EXPECT_NO_THROW(cache.unregister_block(ids[1]));
    EXPECT_NO_THROW(cache.unregister_block(ids[0]));

    EXPECT_EQ(cache.num_entries(), 0);
}

TEST(PrefixCacheTest, UnregisterOutOfRangeIsAtomic) {
    BlockPool pool(2);
    PrefixCache cache(pool, test_namespace_hash());

    expect_failure_preserves_state<std::out_of_range>(
        cache,
        [&] {
            cache.unregister_block(
                static_cast<BlockId>(pool.capacity())
            );
        }
    );
}

TEST(PrefixCacheTest, UnregisterUnregisteredBlockIsAtomic) {
    BlockPool pool(2);
    PrefixCache cache(pool, test_namespace_hash());

    expect_failure_preserves_state<std::invalid_argument>(
        cache,
        [&] {
            cache.unregister_block(0);
        }
    );
}

TEST(PrefixCacheTest, IsRegisteredTracksRegistrationLifecycle) {
    BlockPool pool(2);
    BlockAllocator allocator(pool);
    PrefixCache cache(pool, test_namespace_hash());

    const auto ids = allocator.allocate(1);
    const auto tokens = make_tokens(0);

    EXPECT_FALSE(cache.is_registered(ids[0]));

    ASSERT_TRUE(
        cache.register_block(
            ids[0],
            kRootParentId,
            0,
            tokens
        )
    );

    EXPECT_TRUE(cache.is_registered(ids[0]));

    cache.unregister_block(ids[0]);

    EXPECT_FALSE(cache.is_registered(ids[0]));
    EXPECT_EQ(cache.num_entries(), 0);
}

TEST(PrefixCacheTest, IsRegisteredRejectsOutOfRangeId) {
    BlockPool pool(2);
    PrefixCache cache(pool, test_namespace_hash());

    const auto invalid_id = static_cast<BlockId>(pool.capacity());

    EXPECT_THROW(
        (void)cache.is_registered(invalid_id),
        std::out_of_range
    );

    EXPECT_EQ(cache.num_entries(), 0);
}
