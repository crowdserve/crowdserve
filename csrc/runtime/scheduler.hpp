#pragma once

// M7 static scheduler: queues, static batches and block reservations (SPEC section 5,
// "Runtime (M7)", D-037). Internal to the Runtime; not bound to Python.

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

namespace servellm {

// SchedulerOutput as C++ vectors (SPEC section 6). The binding copies each into a NumPy array
// of the section 6 dtype and builds servellm.runtime.SchedulerOutput.
struct SchedulerOutput {
    std::vector<std::uint64_t> request_ids;
    std::vector<std::uint8_t> is_prefill;  // bool; uint8 because std::vector<bool> has no data()
    std::vector<std::int32_t> input_token_ids;
    std::vector<std::int32_t> query_start_loc;
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> num_cached_tokens;
    std::vector<std::int32_t> context_lens;
    std::vector<std::int32_t> block_tables;  // row-major [R, block_table_width], padded with -1
    std::size_t block_table_width = 0;
    std::vector<std::int64_t> slot_mapping;
};

// Counters behind the prefix-cache and eviction keys of Runtime::stats() (SPEC section 10).
struct SchedulerCounters {
    std::uint64_t prefix_cache_queries = 0;
    std::uint64_t prefix_cache_hits = 0;
    std::uint64_t reused_tokens = 0;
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
        std::size_t max_num_seqs,
        bool enable_prefix_caching
    );

    // SPEC: Runtime.add_request. Checks in order, each std::invalid_argument: id already known
    // (waiting or running); empty prompt; max_new_tokens < 1; prompt + max_new_tokens >
    // max_model_len; ceil((prompt + max_new_tokens) / block_size) > num_blocks.
    void add_request(
        std::uint64_t request_id,
        const std::vector<std::int32_t>& prompt_token_ids,
        std::size_t max_new_tokens
    );

    // SPEC: Runtime.schedule. Forms a static batch when nothing runs, else one decode per
    // running request; empty output when idle.
    SchedulerOutput schedule();

    // SPEC: Runtime.update. sampled_token_ids in the last schedule()'s request_ids order.
    void update(
        const std::vector<std::int32_t>& sampled_token_ids,
        const std::vector<std::uint64_t>& finished_request_ids
    );

    // SPEC: Runtime.abort. Unknown or finished ids are a no-op.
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
    std::size_t max_num_seqs_;
    bool enable_prefix_caching_;

    // One scheduled request of a step, before the SchedulerOutput arrays are built.
    struct Entry {
        std::uint64_t request_id;
        bool is_prefill;
        std::size_t start_position;
        std::vector<std::int32_t> token_ids;
        std::size_t num_cached_tokens;
    };

    void form_batch(std::vector<Entry>& entries);
    void grow_running(std::vector<Entry>& entries);
    SchedulerOutput build_output(const std::vector<Entry>& entries) const;

    std::unordered_map<std::uint64_t, Request> requests_;  // waiting and running
    std::deque<std::uint64_t> waiting_;                    // arrival order
    std::vector<std::uint64_t> running_;                   // batch order
    std::vector<std::uint64_t> last_scheduled_;            // request_ids of the last schedule()
    bool update_pending_ = false;
    std::size_t total_reserved_ = 0;
    SchedulerCounters counters_;
};

}  // namespace servellm
