#pragma once


#include "block_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace servellm {

class PrefixCacheTestAccessor;

class PrefixCache {
public:
    explicit PrefixCache(BlockPool& pool, std::uint64_t namespace_hash);

    static std::uint64_t namespace_hash(
        const std::string& model_id,
        const std::string& revision,
        const std::string& dtype,
        std::uint32_t block_size
    );

    std::vector<std::uint64_t> block_hashes(
        const std::vector<std::int32_t>& token_ids
    ) const;
    // Returns the longest verified cached prefix.
    std::vector<BlockId> match(
        const std::vector<std::int32_t>& token_ids
    ) const;

    // Registers one complete block.
    // Returns false if an identical entry already exists.
    bool register_block(
        BlockId block_id,
        BlockId parent_block_id,
        std::uint32_t parent_generation,
        const std::vector<std::int32_t>& token_ids
    );

    // Removes exactly the registration belonging to block_id.
    void unregister_block(BlockId block_id);

    [[nodiscard]] std::size_t num_entries() const noexcept;
    [[nodiscard]] bool is_registered(BlockId block_id) const;


private:

    friend class PrefixCacheTestAccessor;

    static constexpr BlockId kRootParentId = 0xFFFFFFFF;
    static constexpr std::size_t kBlockSize = 16;

    // One entry in a hash collision bucket.
    struct Entry {
        BlockId block_id;
        std::array<std::int32_t, kBlockSize> token_ids;
        BlockId parent_block_id;
        std::uint32_t parent_generation;
    };

    // Index 1: hash -> collision bucket.
    std::unordered_map<std::uint64_t, std::vector<Entry>> buckets_;

    // Index 2: physical block ID -> registered hash, or empty.
    // Contains exactly pool.capacity() slots.
    std::vector<std::optional<std::uint64_t>> metadata_;
    BlockPool& pool_;
    std::uint64_t namespace_hash_;
};

} // namespace servellm