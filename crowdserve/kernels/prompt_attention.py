"""Attention for the rows that compute a prompt: one call per group instead of one per request."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from crowdserve.runtime import PromptGroup


def prompt_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    groups: list[PromptGroup],
    scale: float,
) -> torch.Tensor:
    """Attention of every prompt token over its own request.

    Args:
        q: [T, num_heads, head_dim], the tokens after the decode rows.
        key_cache: [num_blocks, block_size, num_kv_heads, head_dim].
        value_cache: Same shape as key_cache.
        groups: PromptGroups that together contain each of the T tokens once.
        scale: Attention scaling factor.

    Returns:
        Attention output with shape [T, num_heads, head_dim].
    """
    if sum(len(group.tokens) for group in groups) != len(q):
        raise ValueError("prompt groups do not cover the prompt tokens")

    num_kv_groups = q.shape[1] // key_cache.shape[2]
    output = torch.empty_like(q)

    for group in groups:
        k, v = (
            cache[group.blocks].flatten(1, 2).repeat_interleave(num_kv_groups, dim=2)
            for cache in (key_cache, value_cache)
        )
        attended = F.scaled_dot_product_attention(
            q[group.queries].transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=group.mask,
            scale=scale,
        )
        output[group.tokens] = attended.transpose(1, 2).flatten(0, 1)[group.places]

    return output
