#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace crowdserve {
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

    std::size_t num_cached_tokens = 0;

    std::size_t computed_tokens = 0;
};

[[nodiscard]] std::size_t blocks_for_tokens(std::size_t num_tokens, std::size_t block_size);

}
