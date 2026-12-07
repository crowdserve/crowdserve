import torch
import torch.nn.functional as F  # functional import
from torch import nn


# rms norm block
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype

        x = x.float()

        variance = x.pow(2).mean(dim=-1, keepdim=True)

        x = x * torch.rsqrt(variance + self.eps)

        return self.weight * x.to(input_dtype)


# TODO(M1): Basic RoPE implementation for Qwen2.5.
# TODO(Future): Extend to support additional RoPE variants if required.
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1000000.0):
        super().__init__()
        self.head_dim = head_dim
        # Calculate inverse frequencies
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor):
        positions = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
):
    q_rotated = (q * cos) + (rotate_half(q) * sin)
    k_rotated = (k * cos) + (rotate_half(k) * sin)
    return q_rotated, k_rotated


# grouped query attention(gqa)
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Query, Key and Value projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)

        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)

        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)

        # Output projection
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(self.head_dim, config.rope_theta)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        # Project input into Q, K and V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Reshape into attention heads
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # Apply RoPE to Q and K
        cos, sin = self.rotary_emb(positions)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # Share KV heads across query head groups
        k = k.repeat_interleave(self.num_kv_groups, dim=1)
        v = v.repeat_interleave(self.num_kv_groups, dim=1)
        # Scaled dot-product attention with causal masking
        attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # Combine attention heads
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        # Final output projection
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

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:

        # Attention sublayer
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, positions)
        x = residual + x

        # MLP sublayer
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x

        return x


class LlamaBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Convert token IDs into hidden-dimensional vectors
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Stack all transformer blocks
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )

        # Final normalization
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:

        # Token embeddings: [S] -> [S, hidden_size]
        x = self.embed_tokens(input_ids)

        # Add batch dimension: [S, H] -> [1, S, H]
        x = x.unsqueeze(0)

        # Pass through every transformer block
        for layer in self.layers:
            x = layer(x, positions)

        # Final RMSNorm
        x = self.norm(x)

        return x


class LlamaModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.model = LlamaBackbone(config)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie output weights to input embedding weights
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, kv_cache=None, attn_metadata=None
    ) -> torch.Tensor:

        # M1: No KV cache or scheduler metadata yet
        hidden_states = self.model(input_ids, positions)

        # Only the final position is needed for next-token prediction
        last_hidden_state = hidden_states[:, -1, :]

        # Convert hidden representation into vocabulary logits
        logits = self.lm_head(last_hidden_state)

        return logits
