#include "scheduler.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace crowdserve {
Scheduler::Scheduler(
    KVCacheManager& manager,
    PrefixCache& prefix_cache,
    CacheEvictor& evictor,
    std::size_t num_blocks,
    std::size_t block_size,
    std::size_t max_model_len,
    std::size_t max_num_batched_tokens,
    std::size_t max_num_seqs,
    bool enable_prefix_caching
)
    : manager_(manager),
      prefix_cache_(prefix_cache),
      evictor_(evictor),
      num_blocks_(num_blocks),
      block_size_(block_size),
      max_model_len_(max_model_len),
      max_num_batched_tokens_(max_num_batched_tokens),
      max_num_seqs_(max_num_seqs),
      enable_prefix_caching_(enable_prefix_caching) {}

void Scheduler::add_request(
    std::uint64_t request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::size_t max_new_tokens
) {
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

    if (!fits_model(total_tokens)) {
        throw std::invalid_argument("Prompt plus max_new_tokens exceeds max_model_len");
    }
    if (!fits_pool(total_tokens)) {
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

bool Scheduler::raise_max_new_tokens(std::uint64_t request_id, std::size_t max_new_tokens) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        throw std::invalid_argument("Unknown request id");
    }

    Request& request = it->second;
    if (max_new_tokens <= request.max_new_tokens) {
        return true;
    }

    const std::size_t total_tokens = request.prompt_token_ids.size() + max_new_tokens;
    if (!fits_model(total_tokens) || !fits_pool(total_tokens)) {
        return false;
    }

    request.max_new_tokens = max_new_tokens;
    return true;
}

bool Scheduler::fits_model(std::size_t total_tokens) const noexcept {
    return total_tokens <= max_model_len_;
}

bool Scheduler::fits_pool(std::size_t total_tokens) const {
    return blocks_for_tokens(total_tokens, block_size_) <= num_blocks_;
}

SchedulerOutput Scheduler::schedule() {
    if (update_pending_) {
        throw std::runtime_error("schedule() called before update() for the previous step");
    }

    std::vector<Entry> entries;

    const bool preempted = decode_running(entries);
    if (!preempted) {
        admit_waiting(entries);
    }

    last_scheduled_.clear();
    for (const Entry& entry : entries) {
        last_scheduled_.push_back(entry.request_id);
    }
    update_pending_ = !entries.empty();

    return build_output(entries);
}

bool Scheduler::decode_running(std::vector<Entry>& entries) {
    bool preempted = false;

    for (std::size_t i = 0; i < running_.size(); ++i) {
        const std::uint64_t request_id = running_[i];
        bool has_slot = false;

        while (true) {
            const std::size_t evictor_before = evictor_.size();
            has_slot = manager_.append_slot(request_id);

            if (has_slot) {
                counters_.num_evictions += evictor_before - evictor_.size();
                break;
            }
            if (running_.size() == 1) {
                throw std::runtime_error("The only running request cannot get a block");
            }

            const bool preempts_itself = running_.back() == request_id;
            preempt_last();
            preempted = true;

            if (preempts_itself) {
                break;
            }
        }

        if (!has_slot) {
            break;
        }

        const Request& request = requests_.at(request_id);

        entries.push_back(Entry{
            request_id,
            false,
            request.prompt_token_ids.size() + request.output_token_ids.size() - 1,
            {request.output_token_ids.back()},
            0,
        });
    }

    return preempted;
}

void Scheduler::preempt_last() {
    const std::uint64_t request_id = running_.back();
    Request& request = requests_.at(request_id);

    manager_.free_request(request_id);

    request.status = RequestStatus::kWaiting;
    request.num_cached_tokens = 0;
    request.computed_tokens = 0;

    running_.pop_back();
    waiting_.push_front(request_id);
    ++counters_.num_preemptions;
}

void Scheduler::admit_waiting(std::vector<Entry>& entries) {
    std::size_t scheduled_tokens = entries.size();

    while (!waiting_.empty() && running_.size() < max_num_seqs_) {
        const std::uint64_t request_id = waiting_.front();
        Request& request = requests_.at(request_id);

        std::vector<std::int32_t> tokens = request.prompt_token_ids;
        tokens.insert(
            tokens.end(),
            request.output_token_ids.begin(),
            request.output_token_ids.end()
        );

        std::vector<BlockId> matched;
        if (enable_prefix_caching_) {
            matched = prefix_cache_.match(tokens);

            const std::size_t max_cached_blocks = (tokens.size() - 1) / block_size_;
            if (matched.size() > max_cached_blocks) {
                matched.resize(max_cached_blocks);
            }
        }

        const std::size_t cached_tokens = matched.size() * block_size_;
        const std::size_t suffix_tokens = tokens.size() - cached_tokens;

        if (scheduled_tokens + suffix_tokens > max_num_batched_tokens_) {
            break;
        }

        const auto hits_in_evictor = static_cast<std::size_t>(std::count_if(
            matched.begin(),
            matched.end(),
            [this](BlockId block_id) { return evictor_.contains(block_id); }
        ));
        const std::size_t new_blocks =
            blocks_for_tokens(tokens.size(), block_size_) - matched.size();

        if (!manager_.can_allocate(new_blocks + hits_in_evictor)) {
            break;
        }

        const std::size_t evictor_before = evictor_.size();

        if (!manager_.allocate_for_prefill(
                request_id, tokens, matched, request.prompt_token_ids.size()
            )) {
            throw std::runtime_error("allocate_for_prefill failed after the capacity check");
        }

        counters_.num_evictions += evictor_before - evictor_.size() - hits_in_evictor;

        if (enable_prefix_caching_) {
            ++counters_.prefix_cache_queries;
            if (!matched.empty()) {
                ++counters_.prefix_cache_hits;
            }
            counters_.reused_tokens += cached_tokens;
        }

        request.num_cached_tokens = cached_tokens;
        request.computed_tokens = cached_tokens;
        request.status = RequestStatus::kRunning;
        scheduled_tokens += suffix_tokens;

        waiting_.pop_front();
        running_.push_back(request_id);

        entries.push_back(Entry{
            request_id,
            true,
            cached_tokens,
            std::vector<std::int32_t>(
                tokens.begin() + static_cast<std::ptrdiff_t>(cached_tokens),
                tokens.end()
            ),
            cached_tokens,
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
            continue;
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

        const std::size_t computed =
            request.prompt_token_ids.size() + request.output_token_ids.size();
        manager_.register_completed_blocks(request.id, computed);
        request.computed_tokens = computed;
        request.output_token_ids.push_back(sampled_token_ids[i]);
        manager_.append_token(request.id, sampled_token_ids[i]);
    }

    for (const std::uint64_t request_id : finished_request_ids) {
        manager_.free_request(request_id);
        running_.erase(std::find(running_.begin(), running_.end(), request_id));
        requests_.erase(request_id);
    }

    update_pending_ = false;
}

void Scheduler::abort(std::uint64_t request_id) {
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return;
    }

    if (it->second.status == RequestStatus::kWaiting) {
        waiting_.erase(std::find(waiting_.begin(), waiting_.end(), request_id));
    } else {
        manager_.free_request(request_id);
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

}
