#include "kv_cache_manager.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace servellm {
namespace {

constexpr std::size_t kBlockSize = 16;
constexpr std::uint64_t kNamespaceHash = 123456789ULL;

std::vector<std::int32_t> make_tokens(
    std::size_t count,
    std::int32_t start = 0
) {
    std::vector<std::int32_t> tokens;
    tokens.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        tokens.push_back(start + static_cast<std::int32_t>(i));
    }

    return tokens;
}

struct ManagerHarness {
    BlockPool pool;
    BlockAllocator allocator;
    PrefixCache prefix_cache;
    CacheEvictor evictor;
    KVCacheManager manager;

    explicit ManagerHarness(std::size_t num_blocks)
        : pool(num_blocks),
          allocator(pool),
          prefix_cache(pool, kNamespaceHash),
          evictor(),
          manager(pool, allocator, prefix_cache, evictor, kBlockSize) {}
};

struct ActiveRequest {
    std::vector<std::int32_t> prompt;
    std::vector<BlockId> block_table;
    std::size_t computed_tokens = 0;
};

struct CachedTemplate {
    std::vector<std::int32_t> prompt;
    std::vector<BlockId> block_ids;
    std::vector<std::uint64_t> generations;
};

std::size_t random_index(std::mt19937_64& rng, std::size_t upper_inclusive) {
    std::uniform_int_distribution<std::size_t> distribution(0, upper_inclusive);
    return distribution(rng);
}

std::size_t random_between(
    std::mt19937_64& rng,
    std::size_t lower,
    std::size_t upper
) {
    std::uniform_int_distribution<std::size_t> distribution(lower, upper);
    return distribution(rng);
}

void expect_manager_invariants(
    const ManagerHarness& h,
    const std::unordered_map<std::uint64_t, ActiveRequest>& active_requests,
    const std::string& context
) {
    std::unordered_map<BlockId, std::size_t> expected_reference_counts;

    for (const auto& [request_id, request] : active_requests) {
        const auto actual_table = h.manager.block_table(request_id);
        EXPECT_EQ(actual_table, request.block_table) << context;

        std::unordered_set<BlockId> request_blocks;
        for (const BlockId block_id : request.block_table) {
            EXPECT_TRUE(request_blocks.insert(block_id).second)
                << context << ": duplicate block in request table";
            EXPECT_TRUE(h.pool.is_allocated(block_id))
                << context << ": active request references an unallocated block";
            EXPECT_FALSE(h.evictor.contains(block_id))
                << context << ": active block appears in the eviction list";
            ++expected_reference_counts[block_id];
        }
    }

    std::size_t allocated_blocks = 0;
    std::size_t active_blocks = 0;
    std::size_t cached_blocks = 0;
    const std::size_t capacity = h.pool.capacity();

    for (std::size_t index = 0; index < capacity; ++index) {
        const auto block_id = static_cast<BlockId>(index);
        const bool allocated = h.pool.is_allocated(block_id);
        const bool registered = h.prefix_cache.is_registered(block_id);
        const bool in_eviction_list = h.evictor.contains(block_id);

        if (!allocated) {
            EXPECT_FALSE(registered)
                << context << ": an unallocated block remains registered";
            EXPECT_FALSE(in_eviction_list)
                << context << ": an unallocated block remains in the LRU";
            EXPECT_EQ(expected_reference_counts[block_id], 0U)
                << context << ": an active request references a free block";
            continue;
        }

        ++allocated_blocks;

        const std::uint64_t generation = h.pool.generation(block_id);
        const std::uint32_t actual_ref_count =
            h.pool.ref_count(block_id, generation);
        const std::size_t expected_ref_count = expected_reference_counts[block_id];

        EXPECT_EQ(actual_ref_count, expected_ref_count)
            << context << ": reference count differs from active request ownership";

        if (actual_ref_count > 0) {
            ++active_blocks;
            EXPECT_FALSE(in_eviction_list)
                << context << ": referenced block appears in the LRU";
        } else {
            ++cached_blocks;
            EXPECT_TRUE(registered)
                << context << ": unreferenced allocated block is not registered";
            EXPECT_TRUE(in_eviction_list)
                << context << ": unreferenced registered block is absent from the LRU";
        }

        if (in_eviction_list) {
            EXPECT_TRUE(registered)
                << context << ": LRU contains a block absent from PrefixCache";
            EXPECT_EQ(actual_ref_count, 0U)
                << context << ": LRU contains a referenced block";
        }
    }

    EXPECT_EQ(h.allocator.free_count(), capacity - allocated_blocks) << context;
    EXPECT_EQ(h.evictor.size(), cached_blocks) << context;
    EXPECT_EQ(h.manager.num_cached_blocks(), h.evictor.size()) << context;
    EXPECT_EQ(
        h.allocator.free_count() + active_blocks + cached_blocks,
        capacity
    ) << context << ": free + active + cached must equal pool capacity";
}

using ActiveIterator =
    std::unordered_map<std::uint64_t, ActiveRequest>::iterator;

ActiveIterator choose_active_request(
    std::unordered_map<std::uint64_t, ActiveRequest>& active_requests,
    std::mt19937_64& rng
) {
    auto it = active_requests.begin();
    std::advance(it, static_cast<std::ptrdiff_t>(random_index(rng, active_requests.size() - 1)));
    return it;
}

TEST(KVCacheManagerTest, RejectsInvalidBlockSize) {
    BlockPool pool(4);
    BlockAllocator allocator(pool);
    PrefixCache prefix_cache(pool, kNamespaceHash);
    CacheEvictor evictor;

    EXPECT_THROW(
        KVCacheManager(pool, allocator, prefix_cache, evictor, 8),
        std::invalid_argument
    );
}

TEST(KVCacheManagerTest, AllocatesPromptBlocksAndReleasesByState) {
    ManagerHarness h(4);

    const auto prompt = make_tokens(17);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt, {}));

    const auto table = h.manager.block_table(1);
    ASSERT_EQ(table.size(), 2U);

    h.manager.register_completed_blocks(1, 17);

    EXPECT_TRUE(h.prefix_cache.is_registered(table[0]));
    EXPECT_FALSE(h.prefix_cache.is_registered(table[1]));

    h.manager.free_request(1);

    EXPECT_TRUE(h.pool.is_allocated(table[0]));
    EXPECT_TRUE(h.evictor.contains(table[0]));

    EXPECT_FALSE(h.pool.is_allocated(table[1]));

    EXPECT_EQ(h.manager.num_cached_blocks(), 1U);
    EXPECT_EQ(h.allocator.free_count(), 3U);
}

TEST(KVCacheManagerTest, BlockTableRejectsUnknownRequest) {
    ManagerHarness h(4);

    EXPECT_THROW(
        static_cast<void>(h.manager.block_table(999)),
        std::runtime_error
    );
}

TEST(KVCacheManagerTest, FreeRequestRejectsUnknownRequest) {
    ManagerHarness h(4);

    EXPECT_THROW(h.manager.free_request(999), std::runtime_error);
}

TEST(KVCacheManagerTest, FailedAllocationDoesNotEvictCachedBlocks) {
    ManagerHarness h(2);

    const auto first_prompt = make_tokens(16, 100);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, first_prompt, {}));

    const BlockId cached_id = h.manager.block_table(1)[0];

    h.manager.register_completed_blocks(1, 16);
    h.manager.free_request(1);

    ASSERT_TRUE(h.evictor.contains(cached_id));
    ASSERT_EQ(h.manager.num_cached_blocks(), 1U);

    const auto second_prompt = make_tokens(16, 1000);

    ASSERT_TRUE(h.manager.allocate_for_prefill(2, second_prompt, {}));
    ASSERT_EQ(h.allocator.free_count(), 0U);

    const std::uint32_t generation = h.pool.generation(cached_id);

    EXPECT_FALSE(h.manager.can_allocate(2));

    const auto large_prompt = make_tokens(32, 2000);

    EXPECT_FALSE(h.manager.allocate_for_prefill(3, large_prompt, {}));

    EXPECT_EQ(h.manager.num_cached_blocks(), 1U);
    EXPECT_TRUE(h.evictor.contains(cached_id));
    EXPECT_TRUE(h.prefix_cache.is_registered(cached_id));
    EXPECT_TRUE(h.pool.is_allocated(cached_id));

    EXPECT_EQ(h.pool.ref_count(cached_id, generation), 0U);
    EXPECT_EQ(h.allocator.free_count(), 0U);
}

// Two children share one parent. Plain LRU plus tail-first release
// must place both children before the parent.
TEST(KVCacheManagerTest, TailFirstReleaseEvictsBothChildrenBeforeParent) {
    ManagerHarness h(4);

    const auto prompt_a = make_tokens(32);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt_a, {}));

    const auto table_a = h.manager.block_table(1);
    ASSERT_EQ(table_a.size(), 2U);

    const BlockId parent = table_a[0];
    const BlockId child_a = table_a[1];

    h.manager.register_completed_blocks(1, 32);
    h.manager.free_request(1);

    ASSERT_TRUE(h.evictor.contains(child_a));
    ASSERT_TRUE(h.evictor.contains(parent));

    // The second request shares the parent but has different child tokens.
    auto prompt_b = prompt_a;
    for (std::size_t i = 16; i < 32; ++i) {
        prompt_b[i] += 1000;
    }

    ASSERT_TRUE(h.manager.allocate_for_prefill(2, prompt_b, {parent}));

    const auto table_b = h.manager.block_table(2);
    ASSERT_EQ(table_b.size(), 2U);

    const BlockId child_b = table_b[1];

    h.manager.register_completed_blocks(2, 32);

    ASSERT_TRUE(h.prefix_cache.is_registered(parent));
    ASSERT_TRUE(h.prefix_cache.is_registered(child_a));
    ASSERT_TRUE(h.prefix_cache.is_registered(child_b));

    h.manager.free_request(2);

    // LRU order must now be child_a, child_b, parent.
    ASSERT_TRUE(h.evictor.contains(child_a));
    ASSERT_TRUE(h.evictor.contains(child_b));
    ASSERT_TRUE(h.evictor.contains(parent));

    // The first allocation needs two blocks, so one child is evicted.
    ASSERT_TRUE(h.manager.allocate_for_prefill(3, make_tokens(32, 5000), {}));

    EXPECT_FALSE(h.prefix_cache.is_registered(child_a));
    EXPECT_TRUE(h.prefix_cache.is_registered(child_b));
    EXPECT_TRUE(h.prefix_cache.is_registered(parent));

    // The second allocation needs one block, so the other child is evicted.
    ASSERT_TRUE(h.manager.allocate_for_prefill(4, make_tokens(16, 9000), {}));

    EXPECT_FALSE(h.prefix_cache.is_registered(child_b));
    EXPECT_TRUE(h.prefix_cache.is_registered(parent));

    EXPECT_TRUE(h.evictor.contains(parent));
    EXPECT_EQ(h.manager.num_cached_blocks(), 1U);
}

TEST(KVCacheManagerTest, SharedParentStaysActiveUntilLastRequestReleasesIt) {
    ManagerHarness h(2);

    const auto original_prompt = make_tokens(16);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, original_prompt, {}));

    const BlockId shared_parent = h.manager.block_table(1)[0];

    h.manager.register_completed_blocks(1, 16);

    // The first request still owns the parent.
    ASSERT_FALSE(h.evictor.contains(shared_parent));

    auto second_prompt = original_prompt;
    second_prompt.push_back(999);

    ASSERT_TRUE(h.manager.allocate_for_prefill(2, second_prompt, {shared_parent}));

    // Both requests now reference the same physical block.
    EXPECT_EQ(
        h.pool.ref_count(shared_parent, h.pool.generation(shared_parent)),
        2U
    );

    EXPECT_FALSE(h.evictor.contains(shared_parent));
    EXPECT_FALSE(h.manager.can_allocate(1));

    EXPECT_FALSE(h.manager.allocate_for_prefill(3, make_tokens(16, 3000), {}));

    // Releasing the first request must not cache the shared parent.
    h.manager.free_request(1);

    EXPECT_EQ(
        h.pool.ref_count(shared_parent, h.pool.generation(shared_parent)),
        1U
    );

    EXPECT_FALSE(h.evictor.contains(shared_parent));
    EXPECT_TRUE(h.pool.is_allocated(shared_parent));

    // Only the final release moves the parent into the LRU.
    h.manager.free_request(2);

    EXPECT_EQ(
        h.pool.ref_count(shared_parent, h.pool.generation(shared_parent)),
        0U
    );

    EXPECT_TRUE(h.evictor.contains(shared_parent));
    EXPECT_TRUE(h.prefix_cache.is_registered(shared_parent));
}

TEST(KVCacheManagerTest, CachedPrefixIsActivatedBeforeSuffixAllocation) {
    ManagerHarness h(3);

    const auto prompt = make_tokens(16);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt, {}));

    const BlockId cached_id = h.manager.block_table(1)[0];

    h.manager.register_completed_blocks(1, 16);
    h.manager.free_request(1);

    ASSERT_TRUE(h.evictor.contains(cached_id));

    auto extended_prompt = prompt;
    extended_prompt.push_back(777);

    ASSERT_TRUE(h.manager.allocate_for_prefill(2, extended_prompt, {cached_id}));

    const auto table = h.manager.block_table(2);

    ASSERT_EQ(table.size(), 2U);
    EXPECT_EQ(table[0], cached_id);

    EXPECT_FALSE(h.evictor.contains(cached_id));

    EXPECT_EQ(
        h.pool.ref_count(cached_id, h.pool.generation(cached_id)),
        1U
    );
}

TEST(KVCacheManagerTest, DuplicateRegistrationStopsRemainingChain) {
    ManagerHarness h(4);

    const auto prompt = make_tokens(32);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt, {}));
    ASSERT_TRUE(h.manager.allocate_for_prefill(2, prompt, {}));

    const auto first_table = h.manager.block_table(1);
    const auto second_table = h.manager.block_table(2);

    ASSERT_EQ(first_table.size(), 2U);
    ASSERT_EQ(second_table.size(), 2U);

    h.manager.register_completed_blocks(1, 32);

    ASSERT_TRUE(h.prefix_cache.is_registered(first_table[0]));
    ASSERT_TRUE(h.prefix_cache.is_registered(first_table[1]));

    h.manager.register_completed_blocks(2, 32);

    EXPECT_FALSE(h.prefix_cache.is_registered(second_table[0]));
    EXPECT_FALSE(h.prefix_cache.is_registered(second_table[1]));

    EXPECT_NO_THROW(h.manager.register_completed_blocks(2, 32));

    EXPECT_FALSE(h.prefix_cache.is_registered(second_table[0]));
    EXPECT_FALSE(h.prefix_cache.is_registered(second_table[1]));
}

TEST(KVCacheManagerTest, AppendSlotAllocatesAtBlockBoundary) {
    ManagerHarness h(2);

    const auto prompt = make_tokens(16);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt, {}));
    ASSERT_EQ(h.manager.block_table(1).size(), 1U);

    h.manager.register_completed_blocks(1, 16);

    EXPECT_TRUE(h.manager.append_slot(1));
    EXPECT_EQ(h.manager.block_table(1).size(), 2U);

    // computed_tokens has not advanced, so this is still position 16.
    EXPECT_TRUE(h.manager.append_slot(1));
    EXPECT_EQ(h.manager.block_table(1).size(), 2U);
}

TEST(KVCacheManagerTest, AppendSlotReturnsFalseWhenNoBlockIsAvailable) {
    ManagerHarness h(1);

    const auto prompt = make_tokens(16);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, prompt, {}));

    h.manager.register_completed_blocks(1, 16);

    EXPECT_FALSE(h.manager.append_slot(1));

    EXPECT_EQ(h.manager.block_table(1).size(), 1U);
    EXPECT_EQ(h.allocator.free_count(), 0U);
    EXPECT_EQ(h.manager.num_cached_blocks(), 0U);
}

TEST(KVCacheManagerTest, RejectsComputedTokensBeyondBlockTable) {
    ManagerHarness h(2);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, make_tokens(16), {}));

    EXPECT_THROW(
        h.manager.register_completed_blocks(1, 17),
        std::invalid_argument
    );
}

TEST(KVCacheManagerTest, RejectsComputedTokenCountMovingBackwards) {
    ManagerHarness h(2);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, make_tokens(16), {}));

    h.manager.register_completed_blocks(1, 16);

    EXPECT_THROW(
        h.manager.register_completed_blocks(1, 15),
        std::invalid_argument
    );
}

TEST(KVCacheManagerTest, RegistrationRejectsUnknownRequest) {
    ManagerHarness h(2);

    EXPECT_THROW(
        h.manager.register_completed_blocks(999, 16),
        std::runtime_error
    );
}

// Issue #6: evict a parent, reuse its physical id, and check that the old
// chain is gone and the old (id, generation) handle no longer works.
// Tail-first release (R1) evicts the child before its parent, so valid manager
// operations never leave a registered child behind; the case of a surviving
// stale child entry is covered at the PrefixCache boundary
// (MatchRejectsWrongParentGeneration, RejectsStaleParentGeneration).
TEST(KVCacheManagerTest, EvictedParentReuseInvalidatesOldChainAndHandles) {
    ManagerHarness h(3);

    const auto old_prompt = make_tokens(33);

    ASSERT_TRUE(h.manager.allocate_for_prefill(1, old_prompt, {}));
    h.manager.register_completed_blocks(1, old_prompt.size());

    const auto old_table = h.manager.block_table(1);
    ASSERT_EQ(old_table.size(), 3U);

    const BlockId parent = old_table[0];
    const BlockId child = old_table[1];
    const std::uint32_t old_parent_generation = h.pool.generation(parent);

    ASSERT_EQ(
        h.prefix_cache.match(old_prompt),
        (std::vector<BlockId>{parent, child})
    );

    h.manager.free_request(1);

    ASSERT_TRUE(h.evictor.contains(parent));
    ASSERT_TRUE(h.evictor.contains(child));

    // An unrelated prompt needs every block: both cached blocks are evicted
    // and their ids are handed out again.
    const auto new_prompt = make_tokens(33, 1000);

    ASSERT_TRUE(h.manager.allocate_for_prefill(2, new_prompt, {}));
    h.manager.register_completed_blocks(2, new_prompt.size());

    const auto new_table = h.manager.block_table(2);
    ASSERT_EQ(new_table.size(), 3U);
    ASSERT_TRUE(h.pool.is_allocated(parent));
    ASSERT_EQ(h.manager.num_cached_blocks(), 0U);

    const std::uint32_t new_parent_generation = h.pool.generation(parent);
    EXPECT_GT(new_parent_generation, old_parent_generation);

    // The old chain no longer matches.
    EXPECT_TRUE(h.prefix_cache.match(old_prompt).empty());

    // The old handle is rejected; the current one works.
    EXPECT_THROW(
        (void)h.pool.ref_count(parent, old_parent_generation),
        std::runtime_error
    );
    EXPECT_THROW(
        h.pool.incref(parent, old_parent_generation),
        std::runtime_error
    );
    EXPECT_EQ(h.pool.ref_count(parent, new_parent_generation), 1U);

    // If the reused block is registered again, a link that still names its
    // old generation is rejected as stale.
    // LIFO reuse hands the old parent id back as the new request's first
    // block, so it is registered again under its new generation.
    ASSERT_EQ(new_table[0], parent);
    ASSERT_TRUE(h.prefix_cache.is_registered(parent));

    const BlockId unregistered = new_table.back();
    ASSERT_FALSE(h.prefix_cache.is_registered(unregistered));

    const std::size_t entries_before = h.prefix_cache.num_entries();

    EXPECT_THROW(
        (void)h.prefix_cache.register_block(
            unregistered,
            parent,
            old_parent_generation,
            make_tokens(kBlockSize, 5000)
        ),
        std::invalid_argument
    );
    EXPECT_EQ(h.prefix_cache.num_entries(), entries_before);
    EXPECT_FALSE(h.prefix_cache.is_registered(unregistered));

    h.manager.free_request(2);
}

TEST(KVCacheManagerTest, RandomizedLifecyclePreservesInvariantsAcrossSeeds) {
    constexpr std::size_t kSeeds = 10;
    constexpr std::size_t kOperationsPerSeed = 200;
    constexpr std::size_t kPoolBlocks = 12;
    constexpr std::size_t kMaxActiveRequests = 5;

    for (std::size_t seed = 0; seed < kSeeds; ++seed) {
        SCOPED_TRACE("seed=" + std::to_string(seed));

        ManagerHarness h(kPoolBlocks);
        std::mt19937_64 rng(0x5EED1234ULL + seed * 7919ULL);

        std::unordered_map<std::uint64_t, ActiveRequest> active_requests;
        std::vector<CachedTemplate> templates;
        std::uint64_t next_request_id = 1;
        std::size_t successful_shared_allocations = 0;

        // Deterministically seed the model with one shared block. This makes
        // every seed exercise refcounting even if its random choices are unusual.
        const auto seed_prompt = make_tokens(
            kBlockSize,
            static_cast<std::int32_t>(seed * 10'000'000ULL + 1ULL)
        );
        const std::uint64_t seed_request_id = next_request_id++;
        ASSERT_TRUE(h.manager.allocate_for_prefill(seed_request_id, seed_prompt, {}));
        h.manager.register_completed_blocks(seed_request_id, seed_prompt.size());

        ActiveRequest seed_request;
        seed_request.prompt = seed_prompt;
        seed_request.block_table = h.manager.block_table(seed_request_id);
        seed_request.computed_tokens = seed_prompt.size();
        active_requests.emplace(seed_request_id, std::move(seed_request));

        CachedTemplate seed_template;
        seed_template.prompt = seed_prompt;
        seed_template.block_ids.push_back(
            active_requests.at(seed_request_id).block_table.front()
        );
        seed_template.generations.push_back(
            h.pool.generation(seed_template.block_ids.front())
        );
        templates.push_back(std::move(seed_template));

        const std::uint64_t shared_request_id = next_request_id++;
        auto shared_prompt = seed_prompt;
        shared_prompt.push_back(static_cast<std::int32_t>(1'500'000'000LL + seed));
        ASSERT_TRUE(h.manager.allocate_for_prefill(
            shared_request_id,
            shared_prompt,
            {active_requests.at(seed_request_id).block_table.front()}
        ));
        h.manager.register_completed_blocks(shared_request_id, shared_prompt.size());

        ActiveRequest shared_request;
        shared_request.prompt = shared_prompt;
        shared_request.block_table = h.manager.block_table(shared_request_id);
        shared_request.computed_tokens = shared_prompt.size();
        active_requests.emplace(shared_request_id, std::move(shared_request));
        ++successful_shared_allocations;

        expect_manager_invariants(
            h,
            active_requests,
            "seed=" + std::to_string(seed) + ", deterministic shared-prefix setup"
        );

        for (std::size_t operation = 0; operation < kOperationsPerSeed; ++operation) {
            SCOPED_TRACE("operation=" + std::to_string(operation));

            const std::size_t action = random_between(rng, 0, 99);
            const bool should_allocate =
                active_requests.empty() ||
                (active_requests.size() < kMaxActiveRequests && action < 42);

            if (should_allocate) {
                const std::uint64_t request_id = next_request_id++;
                std::vector<std::int32_t> prompt;
                std::vector<BlockId> cached_prefix;

                const bool use_template =
                    !templates.empty() && random_between(rng, 0, 99) < 65;

                if (use_template) {
                    const CachedTemplate& source =
                        templates[random_index(rng, templates.size() - 1)];
                    prompt = source.prompt;

                    // Extend the source prompt so its complete cached blocks are
                    // eligible as a prefix, while the new request still needs a suffix.
                    const std::size_t extra_tokens = random_between(rng, 1, kBlockSize);
                    for (std::size_t i = 0; i < extra_tokens; ++i) {
                        const auto tail_token = static_cast<std::int32_t>(
                            2'000'000'000LL +
                            static_cast<std::int64_t>(request_id * 32ULL + i)
                        );
                        prompt.push_back(tail_token);
                    }

                    const std::size_t max_cacheable_blocks =
                        (prompt.size() - 1) / kBlockSize;
                    std::size_t valid_source_prefix = 0;

                    for (std::size_t i = 0; i < source.block_ids.size(); ++i) {
                        const BlockId block_id = source.block_ids[i];
                        const std::uint64_t expected_generation = source.generations[i];

                        if (!h.pool.is_allocated(block_id)) {
                            break;
                        }
                        if (h.pool.generation(block_id) != expected_generation) {
                            break;
                        }
                        if (!h.prefix_cache.is_registered(block_id)) {
                            break;
                        }

                        ++valid_source_prefix;
                    }

                    const std::size_t usable_prefix =
                        std::min(valid_source_prefix, max_cacheable_blocks);
                    const std::size_t selected_prefix =
                        usable_prefix == 0 ? 0 : random_between(rng, 0, usable_prefix);

                    cached_prefix.insert(
                        cached_prefix.end(),
                        source.block_ids.begin(),
                        source.block_ids.begin() + static_cast<std::ptrdiff_t>(selected_prefix)
                    );
                } else {
                    // New prompts have one to three complete blocks. They are
                    // registered in full, making them possible future templates.
                    const std::size_t full_blocks = random_between(rng, 1, 3);
                    const auto token_start = static_cast<std::int32_t>(
                        seed * 10'000'000ULL + request_id * 256ULL + 1ULL
                    );
                    prompt = make_tokens(full_blocks * kBlockSize, token_start);
                }

                const bool allocated = h.manager.allocate_for_prefill(
                    request_id,
                    prompt,
                    cached_prefix
                );

                if (allocated) {
                    if (!cached_prefix.empty()) {
                        ++successful_shared_allocations;
                    }

                    h.manager.register_completed_blocks(request_id, prompt.size());

                    ActiveRequest request;
                    request.prompt = prompt;
                    request.block_table = h.manager.block_table(request_id);
                    request.computed_tokens = prompt.size();
                    active_requests.emplace(request_id, std::move(request));

                    // Keep only the leading registered chain. A duplicate hash
                    // can stop registration, so later blocks may not be reusable.
                    CachedTemplate candidate;
                    candidate.prompt = prompt;
                    const std::size_t complete_prompt_blocks = prompt.size() / kBlockSize;

                    for (std::size_t i = 0; i < complete_prompt_blocks; ++i) {
                        const BlockId block_id = active_requests.at(request_id).block_table[i];
                        if (!h.prefix_cache.is_registered(block_id)) {
                            break;
                        }
                        candidate.block_ids.push_back(block_id);
                        candidate.generations.push_back(h.pool.generation(block_id));
                    }

                    if (!candidate.block_ids.empty()) {
                        templates.push_back(std::move(candidate));
                    }
                }
            } else if (action < 64 && !active_requests.empty()) {
                // Release a random request. The manager must turn only its
                // final references into cached LRU entries, tail first.
                auto selected = choose_active_request(active_requests, rng);
                const std::uint64_t request_id = selected->first;
                h.manager.free_request(request_id);
                active_requests.erase(selected);
            } else if (action < 84 && !active_requests.empty()) {
                // Exercise decode-time slot allocation. A true result can mean
                // either that the current slot already exists or a new block
                // was appended; refresh the model table in either case.
                auto selected = choose_active_request(active_requests, rng);
                const std::uint64_t request_id = selected->first;
                ActiveRequest& request = selected->second;

                static_cast<void>(h.manager.append_slot(request_id));
                request.block_table = h.manager.block_table(request_id);

                const std::size_t token_capacity =
                    request.block_table.size() * kBlockSize;
                if (request.computed_tokens < token_capacity) {
                    const std::size_t advance = random_between(rng, 1, kBlockSize);
                    const std::size_t next_computed = std::min(
                        token_capacity,
                        request.computed_tokens + advance
                    );
                    h.manager.register_completed_blocks(request_id, next_computed);
                    request.computed_tokens = next_computed;
                }
            } else if (!active_requests.empty()) {
                // Advance completed-token progress without necessarily
                // allocating another decode slot.
                auto selected = choose_active_request(active_requests, rng);
                const std::uint64_t request_id = selected->first;
                ActiveRequest& request = selected->second;

                const std::size_t token_capacity =
                    request.block_table.size() * kBlockSize;
                if (request.computed_tokens < token_capacity) {
                    const std::size_t advance = random_between(rng, 1, kBlockSize);
                    const std::size_t next_computed = std::min(
                        token_capacity,
                        request.computed_tokens + advance
                    );
                    h.manager.register_completed_blocks(request_id, next_computed);
                    request.computed_tokens = next_computed;
                }
            }

            expect_manager_invariants(
                h,
                active_requests,
                "seed=" + std::to_string(seed) +
                    ", operation=" + std::to_string(operation)
            );
        }

        // Drain all remaining requests and check every intermediate release.
        while (!active_requests.empty()) {
            auto selected = active_requests.begin();
            const std::uint64_t request_id = selected->first;
            h.manager.free_request(request_id);
            active_requests.erase(selected);

            expect_manager_invariants(
                h,
                active_requests,
                "seed=" + std::to_string(seed) + ", final drain"
            );
        }

        expect_manager_invariants(
            h,
            active_requests,
            "seed=" + std::to_string(seed) + ", final state"
        );
        EXPECT_GT(successful_shared_allocations, 0U)
            << "randomized run did not exercise any successful shared-prefix allocation";
    }
}

}  // namespace
}  // namespace servellm
