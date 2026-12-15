import torch
import torch.nn.functional as F

from servellm.model.llama import causal_mask
from servellm.runtime import AttentionMetadata


def write_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write projected keys and values into their physical KV-cache slots.

    Args:
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim].
        value_cache: [num_blocks, block_size, num_kv_heads, head_dim].
        k: [T, num_kv_heads, head_dim].
        v: [T, num_kv_heads, head_dim].
        slot_mapping: [T], mapping each token to a flat physical cache slot.
    """

    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape

    flat_key_cache = key_cache.view(
        num_blocks * block_size,
        num_kv_heads,
        head_dim,
    )
    flat_value_cache = value_cache.view(
        num_blocks * block_size,
        num_kv_heads,
        head_dim,
    )

    flat_key_cache[slot_mapping] = k
    flat_value_cache[slot_mapping] = v


def paged_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Compute reference paged attention, processing each request independently.

    Args:
        q: [T, num_heads, head_dim].
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim].
        value_cache: Same shape as key_cache.
        metadata: AttentionMetadata containing query boundaries, context lengths,
            and physical block tables.
        scale: Attention scaling factor.

    Returns:
        Attention output with shape [T, num_heads, head_dim].
    """
    query_start_loc = metadata.query_start_loc
    context_lens = metadata.context_lens
    block_tables = metadata.block_tables
    block_size = metadata.block_size

    _, num_heads, head_dim = q.shape
    _, _, num_kv_heads, _ = key_cache.shape

    num_kv_groups = num_heads // num_kv_heads

    output = torch.empty_like(q)

    for request_idx in range(len(context_lens)):
        query_start = query_start_loc[request_idx].item()
        query_end = query_start_loc[request_idx + 1].item()
        context_len = context_lens[request_idx].item()

        query_len = query_end - query_start

        request_q = q[query_start:query_end]

        num_blocks_needed = (context_len + block_size - 1) // block_size

        physical_blocks = block_tables[request_idx, :num_blocks_needed]

        # Gather only the blocks belonging to this request's context.
        request_k = key_cache[physical_blocks]
        request_v = value_cache[physical_blocks]

        # Flatten physical blocks into one logical sequence.
        request_k = request_k.reshape(-1, num_kv_heads, head_dim)
        request_v = request_v.reshape(-1, num_kv_heads, head_dim)

        # Discard unused positions in the final block.
        request_k = request_k[:context_len]
        request_v = request_v[:context_len]

        # Expand grouped-query attention KV heads to query-head count.
        request_k = request_k.repeat_interleave(num_kv_groups, dim=1)
        request_v = request_v.repeat_interleave(num_kv_groups, dim=1)

        # SDPA expects [batch, heads, sequence, head_dim].
        request_q = request_q.transpose(0, 1).unsqueeze(0)
        request_k = request_k.transpose(0, 1).unsqueeze(0)
        request_v = request_v.transpose(0, 1).unsqueeze(0)

        mask = causal_mask(query_len, context_len, q.device)

        request_output = F.scaled_dot_product_attention(
            request_q,
            request_k,
            request_v,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )

        # Restore [query_len, num_heads, head_dim].
        output[query_start:query_end] = request_output.squeeze(0).transpose(0, 1)

    return output
