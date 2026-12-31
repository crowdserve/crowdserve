
#pragma once

#include "block_allocator.hpp"
#include "block_pool.hpp"
#include "cache_evictor.hpp"
#include "prefix_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace crowdserve {
class KVCacheManager {
public:
    KVCacheManager(
        BlockPool& pool,
        BlockAllocator& allocator,
        PrefixCache& prefix_cache,
        CacheEvictor& evictor,
        std::size_t block_size,
        bool enable_reply_caching = false
    );

    [[nodiscard]] bool can_allocate(std::size_t count) const;

    bool allocate_for_prefill(
        std::uint64_t request_id,
        const std::vector<std::int32_t>& token_ids,
        const std::vector<BlockId>& cached_block_ids,
        std::optional<std::size_t> num_prompt_tokens = std::nullopt
    );

    void register_completed_blocks(
        std::uint64_t request_id,
        std::size_t computed_tokens
    );

    bool append_slot(std::uint64_t request_id);

    void append_token(
        std::uint64_t request_id,
        std::int32_t token_id
    );

    void free_request(std::uint64_t request_id);

    [[nodiscard]] std::vector<BlockId> block_table(
        std::uint64_t request_id
    ) const;

    [[nodiscard]] std::size_t num_cached_blocks() const noexcept;

private:
    static constexpr BlockId kRootParentId = 0xFFFFFFFF;
    static constexpr std::size_t kRequiredBlockSize = 16;

    struct RequestState {
        std::vector<BlockId> block_table;
        std::vector<std::int32_t> token_ids;

        std::size_t num_prompt_tokens = 0;
        std::size_t computed_tokens = 0;
        std::size_t num_cached_tokens = 0;

        bool registration_stopped = false;
    };

    void evict_blocks(std::size_t count);

    BlockPool& pool_;
    BlockAllocator& allocator_;
    PrefixCache& prefix_cache_;
    CacheEvictor& evictor_;

    std::size_t block_size_;
    bool enable_reply_caching_;

    std::unordered_map<std::uint64_t, RequestState> requests_;
};

}
