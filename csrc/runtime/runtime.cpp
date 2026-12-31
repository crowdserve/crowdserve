#include "runtime.hpp"

#include <stdexcept>

namespace crowdserve {
Runtime::Runtime(
    std::size_t num_blocks,
    std::size_t block_size,
    std::size_t max_model_len,
    std::size_t max_num_batched_tokens,
    std::size_t max_num_seqs,
    std::uint64_t namespace_hash,
    bool enable_prefix_caching,
    bool enable_reply_caching
)
    : num_blocks_(num_blocks),
      pool_(num_blocks),
      allocator_(pool_),
      prefix_cache_(pool_, namespace_hash),
      evictor_(),
      manager_(
          pool_,
          allocator_,
          prefix_cache_,
          evictor_,
          block_size,
          enable_reply_caching
      ),
      scheduler_(
          manager_,
          prefix_cache_,
          evictor_,
          num_blocks,
          block_size,
          max_model_len,
          max_num_batched_tokens,
          max_num_seqs,
          enable_prefix_caching
      ) {
    if (max_num_batched_tokens < max_model_len) {
        throw std::invalid_argument("max_num_batched_tokens must be >= max_model_len");
    }
    if (max_num_seqs < 1 || max_num_seqs > max_num_batched_tokens) {
        throw std::invalid_argument("max_num_seqs must be in [1, max_num_batched_tokens]");
    }
    if (enable_reply_caching && !enable_prefix_caching) {
        throw std::invalid_argument("enable_reply_caching needs enable_prefix_caching");
    }
}

void Runtime::add_request(
    std::uint64_t request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::size_t max_new_tokens
) {
    scheduler_.add_request(request_id, prompt_token_ids, max_new_tokens);
}

bool Runtime::raise_max_new_tokens(std::uint64_t request_id, std::size_t max_new_tokens) {
    return scheduler_.raise_max_new_tokens(request_id, max_new_tokens);
}

SchedulerOutput Runtime::schedule() {
    return scheduler_.schedule();
}

void Runtime::update(
    const std::vector<std::int32_t>& sampled_token_ids,
    const std::vector<std::uint64_t>& finished_request_ids
) {
    scheduler_.update(sampled_token_ids, finished_request_ids);
}

void Runtime::abort(std::uint64_t request_id) {
    scheduler_.abort(request_id);
}

std::map<std::string, std::uint64_t> Runtime::stats() const {
    const std::uint64_t free_blocks = allocator_.free_count();
    const std::uint64_t cached_blocks = evictor_.size();
    const SchedulerCounters& counters = scheduler_.counters();

    return {
        {"prefix_cache_queries", counters.prefix_cache_queries},
        {"prefix_cache_hits", counters.prefix_cache_hits},
        {"reused_tokens", counters.reused_tokens},
        {"free_blocks", free_blocks},
        {"cached_blocks", cached_blocks},
        {"active_blocks", num_blocks_ - free_blocks - cached_blocks},
        {"num_waiting", scheduler_.num_waiting()},
        {"num_running", scheduler_.num_running()},
        {"num_preemptions", counters.num_preemptions},
        {"num_evictions", counters.num_evictions},
    };
}

}
