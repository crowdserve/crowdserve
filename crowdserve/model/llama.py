import torch
import torch.nn.functional as F
from torch import nn

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1000000.0):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.register_buffer("inv_freq", self._frequencies(None), persistent=False)

    def _frequencies(self, device: torch.device | None) -> torch.Tensor:
        exponents = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
        return 1.0 / (self.rope_theta ** (exponents / self.head_dim))

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse)
        self.inv_freq = self._frequencies(self.inv_freq.device)
        return self

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosine and signed sine per position, each [T, 1, head_dim], for `apply_rotary`."""
        positions = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        angles = torch.outer(positions, self.inv_freq)
        cos, sin = angles.cos(), angles.sin()
        return torch.cat((cos, cos), dim=-1)[:, None, :], torch.cat((-sin, sin), dim=-1)[:, None, :]


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys, each [..., T, heads, head_dim], in one pass (D-058)."""
    x = torch.cat((q, k), dim=-2)
    half = x.shape[-1] // 2
    swapped = torch.cat((x[..., half:], x[..., :half]), dim=-1)
    rotated = torch.addcmul(x * cos, swapped, sin).to(x.dtype)
    return rotated[..., : q.shape[-2], :], rotated[..., q.shape[-2] :, :]


def causal_mask(num_queries: int, num_keys: int, device: torch.device) -> torch.Tensor | None:
    """Causal mask aligned to the end of the keys (D-035).

    The queries are the last `num_queries` positions of `num_keys`, so query i may attend to
    keys 0 .. num_keys - num_queries + i. Returns None when every query may see every key
    (a single decode token).
    """
    if num_queries == 1:
        return None
    offset = num_keys - num_queries
    query_pos = torch.arange(num_queries, device=device)[:, None] + offset
    key_pos = torch.arange(num_keys, device=device)[None, :]
    return key_pos <= query_pos


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)

        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)

        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)

        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
        cache_position: int = 0,
        attn_metadata=None,
    ) -> torch.Tensor:

        if attn_metadata is not None:
            from crowdserve.kernels.paged_attention import step_attention
            from crowdserve.kernels.reference import write_kv

            q = self.q_proj(x).view(-1, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(-1, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).view(-1, self.num_kv_heads, self.head_dim)

            q, k = apply_rotary(q, k, *rotary)

            write_kv(
                key_cache,
                value_cache,
                k,
                v,
                attn_metadata.slot_mapping,
            )

            attn_output = step_attention(
                q,
                key_cache,
                value_cache,
                attn_metadata,
                scale=self.head_dim**-0.5,
            )

            attn_output = attn_output.reshape(-1, self.num_heads * self.head_dim)
            return self.o_proj(attn_output)

        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        q, k = apply_rotary(q, k, *rotary)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if key_cache is not None and value_cache is not None:
            key_cache[:, :, cache_position : cache_position + seq_len, :] = k
            value_cache[:, :, cache_position : cache_position + seq_len, :] = v

            k = key_cache[:, :, : cache_position + seq_len, :]
            v = value_cache[:, :, : cache_position + seq_len, :]

        k = k.repeat_interleave(self.num_kv_groups, dim=1)
        v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=causal_mask(seq_len, k.shape[2], x.device),
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        return self.o_proj(attn_output)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        output = gate * up
        return self.down_proj(output)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        self.self_attn = Attention(config)

        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        key_cache: torch.Tensor | None = None,
        value_cache: torch.Tensor | None = None,
        cache_position: int = 0,
        attn_metadata=None,
    ) -> torch.Tensor:

        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(
            x,
            rotary,
            key_cache,
            value_cache,
            cache_position,
            attn_metadata,
        )
        x = residual + x

        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x

        return x


class LlamaBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )

        self.rotary_emb = RotaryEmbedding(self.layers[0].self_attn.head_dim, config.rope_theta)

        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
        cache_position: int = 0,
        attn_metadata=None,
    ) -> torch.Tensor:

        x = self.embed_tokens(input_ids)
        rotary = self.rotary_emb(positions)

        if attn_metadata is None:
            x = x.unsqueeze(0)

        for i, layer in enumerate(self.layers):
            if attn_metadata is not None:
                key_cache, value_cache = kv_cache[i]
                x = layer(
                    x,
                    rotary,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    attn_metadata=attn_metadata,
                )
            elif kv_cache is None:
                x = layer(x, rotary)
            else:
                key_cache, value_cache = kv_cache[i]
                x = layer(
                    x,
                    rotary,
                    key_cache,
                    value_cache,
                    cache_position,
                )

        return self.norm(x)


class LlamaModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.model = LlamaBackbone(config)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.lm_head.weight = self.model.embed_tokens.weight

    def allocate_kv_cache(self, max_seq_len: int) -> KVCache:
        """Contiguous per-layer K/V buffers for one request, M2 only (D-035).

        Each layer gets (key, value), shaped [1, num_kv_heads, max_seq_len, head_dim], stored
        before grouped-query expansion. M4 replaces this with the paged cache.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        kv_cache = []

        for layer in self.model.layers:
            attn = layer.self_attn

            cache_shape = (
                1,
                attn.num_kv_heads,
                max_seq_len,
                attn.head_dim,
            )

            key_cache = torch.empty(
                cache_shape,
                dtype=dtype,
                device=device,
            )

            value_cache = torch.empty(
                cache_shape,
                dtype=dtype,
                device=device,
            )

            kv_cache.append((key_cache, value_cache))

        return kv_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
        attn_metadata=None,
    ) -> torch.Tensor:

        from crowdserve.runtime import AttentionMetadata

        if isinstance(attn_metadata, AttentionMetadata):
            hidden_states = self.model(
                input_ids,
                positions,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
            )

            last_token_indices = attn_metadata.query_start_loc[1:] - 1
            last_hidden_states = hidden_states[last_token_indices]

            return self.lm_head(last_hidden_states)

        cache_position = 0
        if attn_metadata is not None:
            cache_position = attn_metadata.get("cache_position", 0)

        hidden_states = self.model(
            input_ids,
            positions,
            kv_cache,
            cache_position,
        )

        last_hidden_state = hidden_states[:, -1, :]
        return self.lm_head(last_hidden_state)
