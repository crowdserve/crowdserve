
#include "kv_cache_manager.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace servellm {

KVCacheManager::KVCacheManager(
    BlockPool& pool,
    BlockAllocator& allocator,
    PrefixCache& prefix_cache,
    CacheEvictor& evictor,
    std::size_t block_size
)
    : pool_(pool),
      allocator_(allocator),
      prefix_cache_(prefix_cache),
      evictor_(evictor),
      block_size_(block_size) {
    if (block_size_ != kRequiredBlockSize) {
        throw std::invalid_argument(
            "KVCacheManager requires a block size of 16"
        );
    }
}

bool KVCacheManager::can_allocate(std::size_t count) const {
    return count <= allocator_.free_count() + evictor_.size();
}

void KVCacheManager::evict_blocks(std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const BlockId victim = evictor_.pop_lru();
        const std::uint32_t generation = pool_.generation(victim);

        if (pool_.ref_count(victim, generation) != 0) {
            throw std::runtime_error(
                "CacheEvictor contains a referenced block"
            );
        }

        if (!prefix_cache_.is_registered(victim)) {
            throw std::runtime_error(
                "Cached block has no PrefixCache registration"
            );
        }

        // Remove the hash before returning its physical block to the free list.
        prefix_cache_.unregister_block(victim);
        allocator_.free(std::vector<BlockId>{victim});
    }
}

bool KVCacheManager::allocate_for_prefill(
    std::uint64_t request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    const std::vector<BlockId>& cached_block_ids
) {
    if (requests_.find(request_id) != requests_.end()) {
        throw std::runtime_error("Request already exists");
    }

    const std::size_t prompt_size = prompt_token_ids.size();

    const std::size_t prompt_blocks =
        prompt_size / block_size_ +
        (prompt_size % block_size_ != 0 ? 1 : 0);

    // Always leave at least the final prompt token to be computed.
    const std::size_t max_cached_blocks =
        prompt_size == 0 ? 0 : (prompt_size - 1) / block_size_;

    if (cached_block_ids.size() > max_cached_blocks) {
        throw std::invalid_argument(
            "Cached prefix must leave at least one prompt token to compute"
        );
    }

    // Validate the cached prefix before changing references or LRU state.
    std::unordered_set<BlockId> seen;
    seen.reserve(cached_block_ids.size());

    std::size_t cached_blocks_to_reactivate = 0;

    for (BlockId id : cached_block_ids) {
        if (!seen.insert(id).second) {
            throw std::invalid_argument(
                "Cached prefix contains a duplicate block ID"
            );
        }

        if (!pool_.is_allocated(id) || !prefix_cache_.is_registered(id)) {
            throw std::runtime_error(
                "Cached prefix contains an unavailable or unregistered block"
            );
        }

        const std::uint32_t generation = pool_.generation(id);
        const std::uint32_t references = pool_.ref_count(id, generation);
        const bool is_cached = evictor_.contains(id);

        if (is_cached) {
            if (references != 0) {
                throw std::runtime_error(
                    "Cached block unexpectedly has active references"
                );
            }

            ++cached_blocks_to_reactivate;
        } else if (references == 0) {
            throw std::runtime_error(
                "Unreferenced registered block is missing from CacheEvictor"
            );
        }

        if (references == std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Block reference count overflow");
        }
    }

    const std::size_t new_blocks =
        prompt_blocks - cached_block_ids.size();

    // Reactivating cached hits removes them from the evictor.
    // Include this reduction in the capacity preflight.
    if (
        new_blocks >
        std::numeric_limits<std::size_t>::max() -
            cached_blocks_to_reactivate
    ) {
        throw std::overflow_error("Block allocation count overflow");
    }

    const std::size_t required_capacity =
        new_blocks + cached_blocks_to_reactivate;

    if (!can_allocate(required_capacity)) {
        return false;
    }

    RequestState state;

    state.block_table.reserve(prompt_blocks);
    state.block_table.insert(
        state.block_table.end(),
        cached_block_ids.begin(),
        cached_block_ids.end()
    );

    state.prompt_token_ids = prompt_token_ids;

    state.num_cached_tokens =
        cached_block_ids.size() * block_size_;

    // The cached prefix already has valid K/V.
    state.computed_tokens = state.num_cached_tokens;

    requests_.reserve(requests_.size() + 1);

    auto [request_it, inserted] =
        requests_.emplace(request_id, std::move(state));

    if (!inserted) {
        throw std::runtime_error("Request already exists");
    }

    for (BlockId id : cached_block_ids) {
        if (evictor_.contains(id)) {
            evictor_.remove(id);
        }

        pool_.incref(id, pool_.generation(id));
    }

    // Evict only the shortfall after using already-free blocks.
    const std::size_t free_blocks = allocator_.free_count();

    const std::size_t blocks_to_evict =
        new_blocks > free_blocks ? new_blocks - free_blocks : 0;

    evict_blocks(blocks_to_evict);

    const std::vector<BlockId> allocated =
        allocator_.allocate(new_blocks);

    for (BlockId id : allocated) {
        pool_.incref(id, pool_.generation(id));
        request_it->second.block_table.push_back(id);
    }

    return true;
}

void KVCacheManager::register_completed_blocks(
    std::uint64_t request_id,
    std::size_t computed_tokens
) {
    const auto request_it = requests_.find(request_id);

    if (request_it == requests_.end()) {
        throw std::runtime_error("Unknown request ID");
    }

    RequestState& request = request_it->second;

    if (computed_tokens < request.computed_tokens) {
        throw std::invalid_argument(
            "Computed token count cannot move backwards"
        );
    }

    if (
        computed_tokens >
        request.block_table.size() * block_size_
    ) {
        throw std::invalid_argument(
            "Computed token count exceeds the request's block table"
        );
    }

    if (request.registration_stopped) {
        request.computed_tokens = computed_tokens;
        return;
    }

    // D-015: only complete blocks wholly inside the original prompt
    // are eligible for registration.
    const std::size_t eligible_tokens =
        std::min(computed_tokens, request.prompt_token_ids.size());

    const std::size_t complete_prompt_blocks =
        eligible_tokens / block_size_;

    // Process blocks in parent-to-child order.
    for (std::size_t i = 0; i < complete_prompt_blocks; ++i) {
        const BlockId block_id = request.block_table[i];

        // Matched prefix blocks already have registrations.
        if (prefix_cache_.is_registered(block_id)) {
            continue;
        }

        const BlockId parent_id =
            i == 0 ? kRootParentId : request.block_table[i - 1];

        const std::uint32_t parent_generation =
            i == 0 ? 0 : pool_.generation(parent_id);

        const auto first =
            request.prompt_token_ids.begin() +
            static_cast<std::ptrdiff_t>(i * block_size_);

        const std::vector<std::int32_t> block_tokens(
            first,
            first + static_cast<std::ptrdiff_t>(block_size_)
        );

        const bool registered = prefix_cache_.register_block(
            block_id,
            parent_id,
            parent_generation,
            block_tokens
        );

        if (!registered) {
            // R3: do not register descendants of a duplicate block.
            request.registration_stopped = true;
            break;
        }
    }

    request.computed_tokens = computed_tokens;
}

bool KVCacheManager::append_slot(std::uint64_t request_id) {
    const auto request_it = requests_.find(request_id);

    if (request_it == requests_.end()) {
        throw std::runtime_error("Unknown request ID");
    }

    RequestState& request = request_it->second;

    // The next token position determines the required block.
    const std::size_t required_block =
        request.computed_tokens / block_size_;

    if (required_block < request.block_table.size()) {
        return true;
    }

    if (required_block != request.block_table.size()) {
        throw std::runtime_error(
            "Request block table is inconsistent with computed token count"
        );
    }

    // R4: check capacity before evicting anything.
    if (!can_allocate(1)) {
        return false;
    }

    if (allocator_.free_count() == 0) {
        evict_blocks(1);
    }

    const std::vector<BlockId> allocated = allocator_.allocate(1);
    const BlockId id = allocated.front();

    pool_.incref(id, pool_.generation(id));
    request.block_table.push_back(id);

    return true;
}

void KVCacheManager::free_request(std::uint64_t request_id) {
    const auto request_it = requests_.find(request_id);

    if (request_it == requests_.end()) {
        throw std::runtime_error("Unknown request ID");
    }

    RequestState& request = request_it->second;

    // R1: release blocks in reverse order, tail first.
    for (
        auto it = request.block_table.rbegin();
        it != request.block_table.rend();
        ++it
    ) {
        const BlockId id = *it;
        const std::uint32_t generation = pool_.generation(id);

        const std::uint32_t remaining =
            pool_.decref(id, generation);

        // Another request still references this block.
        if (remaining != 0) {
            continue;
        }

        if (prefix_cache_.is_registered(id)) {
            // ACTIVE -> CACHED
            evictor_.add(id);
        } else {
            // ACTIVE -> FREE
            allocator_.free(std::vector<BlockId>{id});
        }
    }

    requests_.erase(request_it);
}

std::vector<BlockId> KVCacheManager::block_table(
    std::uint64_t request_id
) const {
    const auto request_it = requests_.find(request_id);

    if (request_it == requests_.end()) {
        throw std::runtime_error("Unknown request ID");
    }

    return request_it->second.block_table;
}

std::size_t KVCacheManager::num_cached_blocks() const noexcept {
    return evictor_.size();
}

}  // namespace servellm
