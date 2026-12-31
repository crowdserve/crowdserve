#pragma once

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

namespace crowdserve {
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

    [[nodiscard]] bool raise_max_new_tokens(std::uint64_t request_id, std::size_t max_new_tokens);

    SchedulerOutput schedule();

    void update(
        const std::vector<std::int32_t>& sampled_token_ids,
        const std::vector<std::uint64_t>& finished_request_ids
    );

    void abort(std::uint64_t request_id);

    [[nodiscard]] std::map<std::string, std::uint64_t> stats() const;

private:
    std::size_t num_blocks_;

    BlockPool pool_;
    BlockAllocator allocator_;
    PrefixCache prefix_cache_;
    CacheEvictor evictor_;
    KVCacheManager manager_;
    Scheduler scheduler_;
};

}
