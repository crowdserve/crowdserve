#pragma once

#include "cache_evictor.hpp"
#include "kv_cache_manager.hpp"
#include "prefix_cache.hpp"
#include "request.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crowdserve {
struct SchedulerOutput {
    std::vector<std::uint64_t> request_ids;
    std::vector<std::uint8_t> is_prefill;
    std::vector<std::int32_t> input_token_ids;
    std::vector<std::int32_t> query_start_loc;
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> num_cached_tokens;
    std::vector<std::int32_t> context_lens;
    std::vector<std::int32_t> block_tables;
    std::size_t block_table_width = 0;
    std::vector<std::int64_t> slot_mapping;
};

struct SchedulerCounters {
    std::uint64_t prefix_cache_queries = 0;
    std::uint64_t prefix_cache_hits = 0;
    std::uint64_t reused_tokens = 0;
    std::uint64_t num_preemptions = 0;
    std::uint64_t num_evictions = 0;
};

class Scheduler {
public:
    Scheduler(
        KVCacheManager& manager,
        PrefixCache& prefix_cache,
        CacheEvictor& evictor,
        std::size_t num_blocks,
        std::size_t block_size,
        std::size_t max_model_len,
        std::size_t max_num_batched_tokens,
        std::size_t max_num_seqs,
        bool enable_prefix_caching
    );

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

    [[nodiscard]] std::size_t num_waiting() const noexcept;
    [[nodiscard]] std::size_t num_running() const noexcept;
    [[nodiscard]] const SchedulerCounters& counters() const noexcept;

private:
    KVCacheManager& manager_;
    PrefixCache& prefix_cache_;
    CacheEvictor& evictor_;

    std::size_t num_blocks_;
    std::size_t block_size_;
    std::size_t max_model_len_;
    std::size_t max_num_batched_tokens_;
    std::size_t max_num_seqs_;
    bool enable_prefix_caching_;

    struct Entry {
        std::uint64_t request_id;
        bool is_prefill;
        std::size_t start_position;
        std::vector<std::int32_t> token_ids;
        std::size_t num_cached_tokens;
    };

    [[nodiscard]] bool fits_model(std::size_t total_tokens) const noexcept;
    [[nodiscard]] bool fits_pool(std::size_t total_tokens) const;
    bool decode_running(std::vector<Entry>& entries);
    void admit_waiting(std::vector<Entry>& entries);
    void preempt_last();
    SchedulerOutput build_output(const std::vector<Entry>& entries) const;

    std::unordered_map<std::uint64_t, Request> requests_;
    std::deque<std::uint64_t> waiting_;
    std::vector<std::uint64_t> running_;
    std::vector<std::uint64_t> last_scheduled_;
    bool update_pending_ = false;
    SchedulerCounters counters_;
};

}
