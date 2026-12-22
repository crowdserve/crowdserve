#include "scheduler.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace servellm {

Scheduler::Scheduler(
    KVCacheManager& manager,
    PrefixCache& prefix_cache,
    CacheEvictor& evictor,
    std::size_t num_blocks,
    std::size_t block_size,
    std::size_t max_model_len,
    std::size_t max_num_seqs,
    bool enable_prefix_caching
)
    : manager_(manager),
      prefix_cache_(prefix_cache),
      evictor_(evictor),
      num_blocks_(num_blocks),
      block_size_(block_size),
      max_model_len_(max_model_len),
      max_num_seqs_(max_num_seqs),
      enable_prefix_caching_(enable_prefix_caching) {}

void Scheduler::add_request(
    std::uint64_t request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::size_t max_new_tokens
) {
    // Checked in this order (SPEC section 5, "Runtime (M7)").
    if (requests_.contains(request_id)) {
        throw std::invalid_argument("Request id already exists");
    }
    if (prompt_token_ids.empty()) {
        throw std::invalid_argument("Prompt must not be empty");
    }
    if (max_new_tokens < 1) {
        throw std::invalid_argument("max_new_tokens must be at least 1");
    }

    const std::size_t total_tokens = prompt_token_ids.size() + max_new_tokens;

    if (total_tokens > max_model_len_) {
        throw std::invalid_argument("Prompt plus max_new_tokens exceeds max_model_len");
    }
    if (blocks_for_tokens(total_tokens, block_size_) > num_blocks_) {
        throw std::invalid_argument("Request needs more blocks than the pool holds");
    }

    Request request;
    request.id = request_id;
    request.prompt_token_ids = prompt_token_ids;
    request.max_new_tokens = max_new_tokens;
    request.status = RequestStatus::kWaiting;

    requests_.emplace(request_id, std::move(request));
    waiting_.push_back(request_id);
}

SchedulerOutput Scheduler::schedule() {
    if (update_pending_) {
        throw std::runtime_error("schedule() called before update() for the previous step");
    }

    std::vector<Entry> entries;

    if (running_.empty()) {
        form_batch(entries);
    } else {
        grow_running(entries);
    }

    last_scheduled_.clear();
    for (const Entry& entry : entries) {
        last_scheduled_.push_back(entry.request_id);
    }
    update_pending_ = !entries.empty();

    return build_output(entries);
}

void Scheduler::form_batch(std::vector<Entry>& entries) {
    // Static batch (D-037): arrival order, at most max_num_seqs, stop at the first request
    // whose prompt blocks plus reservation do not fit.
    while (!waiting_.empty() && running_.size() < max_num_seqs_) {
        const std::uint64_t request_id = waiting_.front();
        Request& request = requests_.at(request_id);
        const std::size_t prompt_len = request.prompt_token_ids.size();

        std::vector<BlockId> matched;
        if (enable_prefix_caching_) {
            matched = prefix_cache_.match(request.prompt_token_ids);

            // Always compute at least the last prompt token.
            const std::size_t max_cached_blocks = (prompt_len - 1) / block_size_;
            if (matched.size() > max_cached_blocks) {
                matched.resize(max_cached_blocks);
            }
        }

        const std::size_t prompt_blocks = blocks_for_tokens(prompt_len, block_size_);
        const std::size_t total_blocks =
            blocks_for_tokens(prompt_len + request.max_new_tokens, block_size_);
        const std::size_t reserve = total_blocks - prompt_blocks;

        // Matched blocks in the evictor leave it when referenced, so they count against
        // free + cached like new blocks do.
        const auto hits_in_evictor = static_cast<std::size_t>(std::count_if(
            matched.begin(),
            matched.end(),
            [this](BlockId block_id) { return evictor_.contains(block_id); }
        ));

        const std::size_t needed =
            (prompt_blocks - matched.size()) + hits_in_evictor + reserve + total_reserved_;

        if (!manager_.can_allocate(needed)) {
            break;
        }

        const std::size_t evictor_before = evictor_.size();

        if (!manager_.allocate_for_prefill(request_id, request.prompt_token_ids, matched)) {
            throw std::runtime_error("allocate_for_prefill failed after the capacity check");
        }

        counters_.num_evictions += evictor_before - evictor_.size() - hits_in_evictor;

        if (enable_prefix_caching_) {
            ++counters_.prefix_cache_queries;
            if (!matched.empty()) {
                ++counters_.prefix_cache_hits;
            }
            counters_.reused_tokens += matched.size() * block_size_;
        }

        request.num_cached_tokens = matched.size() * block_size_;
        request.computed_tokens = request.num_cached_tokens;
        request.reserved_blocks = reserve;
        request.status = RequestStatus::kRunning;
        total_reserved_ += reserve;

        waiting_.pop_front();
        running_.push_back(request_id);

        entries.push_back(Entry{
            request_id,
            true,
            request.num_cached_tokens,
            std::vector<std::int32_t>(
                request.prompt_token_ids.begin() +
                    static_cast<std::ptrdiff_t>(request.num_cached_tokens),
                request.prompt_token_ids.end()
            ),
            request.num_cached_tokens,
        });
    }
}

void Scheduler::grow_running(std::vector<Entry>& entries) {
    // One decode per running request, in batch order.
    for (const std::uint64_t request_id : running_) {
        Request& request = requests_.at(request_id);

        const std::size_t blocks_before = manager_.block_table(request_id).size();
        const std::size_t evictor_before = evictor_.size();

        if (!manager_.append_slot(request_id)) {
            throw std::runtime_error("append_slot failed inside a reserved static batch");
        }

        counters_.num_evictions += evictor_before - evictor_.size();

        if (manager_.block_table(request_id).size() > blocks_before) {
            if (request.reserved_blocks == 0) {
                throw std::runtime_error("Request used more blocks than it reserved");
            }
            --request.reserved_blocks;
            --total_reserved_;
        }

        const std::size_t position =
            request.prompt_token_ids.size() + request.output_token_ids.size() - 1;

        entries.push_back(Entry{
            request_id,
            false,
            position,
            {request.output_token_ids.back()},
            0,
        });
    }
}

SchedulerOutput Scheduler::build_output(const std::vector<Entry>& entries) const {
    SchedulerOutput output;
    output.query_start_loc.push_back(0);

    std::vector<std::vector<BlockId>> tables;
    tables.reserve(entries.size());

    for (const Entry& entry : entries) {
        std::vector<BlockId> table = manager_.block_table(entry.request_id);

        output.request_ids.push_back(entry.request_id);
        output.is_prefill.push_back(entry.is_prefill ? 1 : 0);
        output.num_cached_tokens.push_back(static_cast<std::int32_t>(entry.num_cached_tokens));

        for (std::size_t i = 0; i < entry.token_ids.size(); ++i) {
            const std::size_t position = entry.start_position + i;
            output.input_token_ids.push_back(entry.token_ids[i]);
            output.positions.push_back(static_cast<std::int32_t>(position));
            output.slot_mapping.push_back(
                static_cast<std::int64_t>(table.at(position / block_size_)) *
                    static_cast<std::int64_t>(block_size_) +
                static_cast<std::int64_t>(position % block_size_)
            );
        }

        output.query_start_loc.push_back(
            output.query_start_loc.back() + static_cast<std::int32_t>(entry.token_ids.size())
        );
        output.context_lens.push_back(
            static_cast<std::int32_t>(entry.start_position + entry.token_ids.size())
        );

        output.block_table_width = std::max(output.block_table_width, table.size());
        tables.push_back(std::move(table));
    }

    for (const std::vector<BlockId>& table : tables) {
        for (std::size_t i = 0; i < output.block_table_width; ++i) {
            output.block_tables.push_back(
                i < table.size() ? static_cast<std::int32_t>(table[i]) : -1
            );
        }
    }

    return output;
}

void Scheduler::update(
    const std::vector<std::int32_t>& sampled_token_ids,
    const std::vector<std::uint64_t>& finished_request_ids
) {
    if (!update_pending_) {
        throw std::runtime_error("update() needs exactly one preceding schedule()");
    }
    if (sampled_token_ids.size() != last_scheduled_.size()) {
        throw std::invalid_argument("Need one sampled token per scheduled request");
    }

    // Validate everything before changing state.
    std::unordered_set<std::uint64_t> finished;
    for (const std::uint64_t request_id : finished_request_ids) {
        const auto it = requests_.find(request_id);
        if (it == requests_.end() || it->second.status != RequestStatus::kRunning) {
            throw std::invalid_argument("Finished request is not running");
        }
        if (!finished.insert(request_id).second) {
            throw std::invalid_argument("Finished request listed twice");
        }
    }

    for (const std::uint64_t request_id : last_scheduled_) {
        const auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            continue;  // aborted after schedule(): its slot is ignored
        }
        const Request& request = it->second;
        if (request.output_token_ids.size() + 1 >= request.max_new_tokens &&
            !finished.contains(request_id)) {
            throw std::invalid_argument("Request reached max_new_tokens without finishing");
        }
    }

    for (std::size_t i = 0; i < last_scheduled_.size(); ++i) {
        const auto it = requests_.find(last_scheduled_[i]);
        if (it == requests_.end()) {
            continue;
        }
        Request& request = it->second;

        // Everything up to and including this step's last position now has K/V.
        const std::size_t computed =
            request.prompt_token_ids.size() + request.output_token_ids.size();
        manager_.register_completed_blocks(request.id, computed);
        request.computed_tokens = computed;
        request.output_token_ids.push_back(sampled_token_ids[i]);
    }

    for (const std::uint64_t request_id : finished_request_ids) {
        Request& request = requests_.at(request_id);
        manager_.free_request(request_id);
        total_reserved_ -= request.reserved_blocks;
        running_.erase(std::find(running_.begin(), running_.end(), request_id));
        requests_.erase(request_id);
    }

    update_pending_ = false;
}

void Scheduler::abort(std::uint64_t request_id) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return;  // unknown or already finished
    }

    if (it->second.status == RequestStatus::kWaiting) {
        waiting_.erase(std::find(waiting_.begin(), waiting_.end(), request_id));
    } else {
        manager_.free_request(request_id);
        total_reserved_ -= it->second.reserved_blocks;
        running_.erase(std::find(running_.begin(), running_.end(), request_id));
    }

    requests_.erase(it);
}

std::size_t Scheduler::num_waiting() const noexcept {
    return waiting_.size();
}

std::size_t Scheduler::num_running() const noexcept {
    return running_.size();
}

const SchedulerCounters& Scheduler::counters() const noexcept {
    return counters_;
}

}  // namespace servellm
