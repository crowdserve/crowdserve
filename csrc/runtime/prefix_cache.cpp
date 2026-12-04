
#include "prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace servellm {

namespace {

// FNV-1a 64-bit constants.
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

constexpr std::size_t kBlockSize = 16;

// Unsigned uint64_t multiplication wraps modulo 2^64.
std::uint64_t fnv1a64(
    const std::uint8_t* data,
    std::size_t size
) noexcept {
    std::uint64_t hash = kFnvOffsetBasis;

    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= kFnvPrime;
    }

    return hash;
}

// Append a uint64 value in little-endian byte order.
void append_u64_le(
    std::vector<std::uint8_t>& bytes,
    std::uint64_t value
) {
    for (std::size_t i = 0; i < 8; ++i) {
        bytes.push_back(
            static_cast<std::uint8_t>(value >> (8 * i))
        );
    }
}

// Append an int32 value in little-endian byte order.
void append_i32_le(
    std::vector<std::uint8_t>& bytes,
    std::int32_t value
) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value);

    for (std::size_t i = 0; i < 4; ++i) {
        bytes.push_back(
            static_cast<std::uint8_t>(bits >> (8 * i))
        );
    }
}

// Hash one complete block using its parent's hash.
std::uint64_t hash_block(
    std::uint64_t parent_hash,
    const std::array<std::int32_t, kBlockSize>& token_ids
) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(8 + kBlockSize * 4);

    append_u64_le(bytes, parent_hash);

    for (const std::int32_t token_id : token_ids) {
        append_i32_le(bytes, token_id);
    }

    return fnv1a64(bytes.data(), bytes.size());
}

}  // namespace

PrefixCache::PrefixCache(
    BlockPool& pool,
    std::uint64_t namespace_hash
)
    : metadata_(pool.capacity(), std::nullopt),
      pool_(pool),
      namespace_hash_(namespace_hash) {}

std::uint64_t PrefixCache::namespace_hash(
    const std::string& model_id,
    const std::string& revision,
    const std::string& dtype,
    std::uint32_t block_size
) {
    const std::string value =
        "servellm-kv-v1|" +
        model_id + "|" +
        revision + "|" +
        dtype + "|" +
        std::to_string(block_size);

    return fnv1a64(
        reinterpret_cast<const std::uint8_t*>(value.data()),
        value.size()
    );
}

std::vector<std::uint64_t> PrefixCache::block_hashes(
    const std::vector<std::int32_t>& token_ids
) const {
    const std::size_t complete_blocks =
        token_ids.size() / kBlockSize;

    std::vector<std::uint64_t> hashes;
    hashes.reserve(complete_blocks);

    std::uint64_t parent_hash = namespace_hash_;

    for (std::size_t block = 0; block < complete_blocks; ++block) {
        std::array<std::int32_t, kBlockSize> block_tokens{};

        const std::size_t start = block * kBlockSize;

        for (std::size_t i = 0; i < kBlockSize; ++i) {
            block_tokens[i] = token_ids[start + i];
        }

        const std::uint64_t current_hash =
            hash_block(parent_hash, block_tokens);

        hashes.push_back(current_hash);
        parent_hash = current_hash;
    }

    return hashes;
}

// --------------------------------------------------
// Longest verified prefix lookup
// --------------------------------------------------

std::vector<BlockId> PrefixCache::match(
    const std::vector<std::int32_t>& token_ids
) const {
    const auto hashes = block_hashes(token_ids);

    std::vector<BlockId> matched_blocks;
    matched_blocks.reserve(hashes.size());

    for (std::size_t block = 0; block < hashes.size(); ++block) {
        const auto bucket_it = buckets_.find(hashes[block]);

        // No candidate exists for this hash.
        if (bucket_it == buckets_.end()) {
            break;
        }

        // Extract the requested block's tokens.
        std::array<std::int32_t, kBlockSize> requested_tokens{};

        const std::size_t start = block * kBlockSize;

        for (std::size_t i = 0; i < kBlockSize; ++i) {
            requested_tokens[i] = token_ids[start + i];
        }

        // Determine the expected parent reference.
        BlockId expected_parent_id;
        std::uint32_t expected_parent_generation;

        if (block == 0) {
            expected_parent_id = kRootParentId;
            expected_parent_generation = 0;
        } else {
            expected_parent_id = matched_blocks.back();
            expected_parent_generation =
                pool_.generation(expected_parent_id);
        }

        // Search the collision bucket for an exact match.
        const auto& bucket = bucket_it->second;

        const auto entry_it = std::find_if(
            bucket.begin(),
            bucket.end(),
            [&](const Entry& entry) {
                return entry.token_ids == requested_tokens &&
                       entry.parent_block_id == expected_parent_id &&
                       entry.parent_generation ==
                           expected_parent_generation;
            }
        );

        // Hash collision or mismatched parent/token data:
        // stop at the first unverified block.
        if (entry_it == bucket.end()) {
            break;
        }

        matched_blocks.push_back(entry_it->block_id);
    }

    return matched_blocks;
}

// --------------------------------------------------
// Register one block
// --------------------------------------------------

bool PrefixCache::register_block(
    BlockId block_id,
    BlockId parent_block_id,
    std::uint32_t parent_generation,
    const std::vector<std::int32_t>& token_ids
) {
    // Validation 1: child ID must be within capacity.
    if (block_id >= pool_.capacity()) {
        throw std::out_of_range("Invalid child block ID");
    }

    // Validation 2: non-root parent ID must be within capacity.
    if (parent_block_id != kRootParentId &&
        parent_block_id >= pool_.capacity()) {
        throw std::out_of_range("Invalid parent block ID");
    }

    // Validation 3: exactly one full block of tokens is required.
    if (token_ids.size() != kBlockSize) {
        throw std::invalid_argument(
            "A registered block must contain exactly 16 tokens"
        );
    }

    // Validation 4: the child must currently be allocated.
    if (!pool_.is_allocated(block_id)) {
        throw std::invalid_argument("Child block is not allocated");
    }

    // Validation 5: the child must not already be registered.
    if (metadata_[block_id].has_value()) {
        throw std::invalid_argument("Child block is already registered");
    }

    // Validation 6: root sentinel must have generation zero.
    if (parent_block_id == kRootParentId) {
        if (parent_generation != 0) {
            throw std::invalid_argument(
                "Root parent generation must be zero"
            );
        }
    }

    // Validation 7: a normal parent must exist and be current.
    std::uint64_t parent_hash;

    if (parent_block_id == kRootParentId) {
        parent_hash = namespace_hash_;
    } else {
        if (!metadata_[parent_block_id].has_value()) {
            throw std::invalid_argument("Parent block is not registered");
        }

        if (parent_generation != pool_.generation(parent_block_id)) {
            throw std::invalid_argument("Parent generation is stale");
        }

        parent_hash = metadata_[parent_block_id].value();
    }

    // Validation 8: compute the child's hash only after validation.
    std::array<std::int32_t, kBlockSize> block_tokens{};

    for (std::size_t i = 0; i < kBlockSize; ++i) {
        block_tokens[i] = token_ids[i];
    }

    const std::uint64_t child_hash =
        hash_block(parent_hash, block_tokens);

    // Check whether an identical entry already exists.
    auto bucket_it = buckets_.find(child_hash);

    if (bucket_it != buckets_.end()) {
        const auto& bucket = bucket_it->second;

        const auto duplicate_it = std::find_if(
            bucket.begin(),
            bucket.end(),
            [&](const Entry& entry) {
                return entry.token_ids == block_tokens &&
                       entry.parent_block_id == parent_block_id &&
                       entry.parent_generation == parent_generation;
            }
        );

        if (duplicate_it != bucket.end()) {
            // No mutation: the existing entry remains registered.
            return false;
        }

        // Hash collision with a different entry.
        // Append another candidate to the existing bucket.
        bucket_it->second.push_back(
            Entry{
                block_id,
                block_tokens,
                parent_block_id,
                parent_generation
            }
        );

        metadata_[block_id] = child_hash;
        return true;
    }

    // No bucket exists yet. Create one.
    auto new_bucket_it = buckets_.try_emplace(child_hash).first;

    try {
        new_bucket_it->second.push_back(
            Entry{
                block_id,
                block_tokens,
                parent_block_id,
                parent_generation
            }
        );
    } catch (...) {
        // Roll back the newly created empty bucket.
        buckets_.erase(new_bucket_it);
        throw;
    }

    // Update the direct-address metadata only after insertion succeeds.
    metadata_[block_id] = child_hash;

    return true;
}

// --------------------------------------------------
// Unregister one block
// --------------------------------------------------

void PrefixCache::unregister_block(BlockId block_id) {
    // Validation 1: block ID must be within capacity.
    if (block_id >= pool_.capacity()) {
        throw std::out_of_range("Invalid block ID");
    }

    // Validation 2: the block must currently be registered.
    if (!metadata_[block_id].has_value()) {
        throw std::invalid_argument("Block is not registered");
    }

    // Read the block's registered hash directly from metadata.
    const std::uint64_t hash = metadata_[block_id].value();

    // Locate the corresponding collision bucket.
    const auto bucket_it = buckets_.find(hash);
    assert(bucket_it != buckets_.end());

    auto& bucket = bucket_it->second;

    // Find the exact physical block entry before changing anything.
    const auto entry_it = std::find_if(
        bucket.begin(),
        bucket.end(),
        [&](const Entry& entry) {
            return entry.block_id == block_id;
        }
    );

    // These conditions represent internal invariant violations.
    assert(entry_it != bucket.end());

    // Remove exactly this entry.
    bucket.erase(entry_it);

    // Remove the hash key if its collision bucket is now empty.
    if (bucket.empty()) {
        buckets_.erase(bucket_it);
    }

    // Clear the direct-address metadata slot.
    metadata_[block_id] = std::nullopt;
}

bool PrefixCache::is_registered(BlockId block_id) const {
    if (block_id >= pool_.capacity()) {
        throw std::out_of_range("Invalid block ID");
    }

    return metadata_[block_id].has_value();
}

// --------------------------------------------------
// Number of registered entries
// --------------------------------------------------

std::size_t PrefixCache::num_entries() const noexcept {
    std::size_t count = 0;

    for (const auto& [hash, bucket] : buckets_) {
        (void)hash;
        count += bucket.size();
    }

    return count;
}

}  // namespace servellm
