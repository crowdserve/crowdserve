#pragma once

// Request state for the M7 Runtime (SPEC section 5, "Runtime (M7)", D-037).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace servellm {

enum class RequestStatus {
    kWaiting,
    kRunning,
    kFinished,
};

struct Request {
    std::uint64_t id = 0;
    std::vector<std::int32_t> prompt_token_ids;
    std::vector<std::int32_t> output_token_ids;
    std::size_t max_new_tokens = 0;
    RequestStatus status = RequestStatus::kWaiting;

    // Tokens served from the prefix cache at admission: matched blocks × block size.
    std::size_t num_cached_tokens = 0;

    // Token positions with K/V written, [0, computed_tokens); what update() reports to
    // KVCacheManager::register_completed_blocks (D-031).
    std::size_t computed_tokens = 0;

    // Decode blocks promised at admission but not yet allocated by append_slot (D-037).
    std::size_t reserved_blocks = 0;
};

// Number of blocks needed to hold num_tokens token positions: ceil(num_tokens / block_size).
[[nodiscard]] std::size_t blocks_for_tokens(std::size_t num_tokens, std::size_t block_size);

}  // namespace servellm
