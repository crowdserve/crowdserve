#pragma once

// The object Python uses from M7 (SPEC section 5, "Runtime (M7)", D-037). Owns the block
// bookkeeping and the scheduler; holds only integers, never tensors (ARCHITECTURE section 2).

#include "block_allocator.hpp"
#include "block_pool.hpp"
#include "cache_evictor.hpp"
#include "kv_cache_manager.hpp"
#include "prefix_cache.hpp"
#include "scheduler.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace servellm {

class Runtime {
public:
    Runtime(
        std::size_t num_blocks,
        std::size_t block_size,
        std::size_t max_model_len,
        std::size_t max_num_batched_tokens,
        std::size_t max_num_seqs,
        std::uint64_t namespace_hash,
        bool enable_prefix_caching,
        bool enable_reply_caching
    );

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    void add_request(
        std::uint64_t request_id,
        const std::vector<std::int32_t>& prompt_token_ids,
        std::size_t max_new_tokens
    );

    SchedulerOutput schedule();

    void update(
        const std::vector<std::int32_t>& sampled_token_ids,
        const std::vector<std::uint64_t>& finished_request_ids
    );

    void abort(std::uint64_t request_id);

    // The SPEC section 10 keys: prefix_cache_queries, prefix_cache_hits, reused_tokens,
    // free_blocks, cached_blocks, active_blocks, num_waiting, num_running, num_preemptions,
    // num_evictions.
    [[nodiscard]] std::map<std::string, std::uint64_t> stats() const;

private:
    // Declaration order is construction order: each member uses the ones above it.
    std::size_t num_blocks_;
    std::size_t max_num_batched_tokens_;  // unused in M7 (no token budget); M8
    bool enable_reply_caching_;           // unused until M13

    BlockPool pool_;
    BlockAllocator allocator_;
    PrefixCache prefix_cache_;
    CacheEvictor evictor_;
    KVCacheManager manager_;
    Scheduler scheduler_;
};

}  // namespace servellm
