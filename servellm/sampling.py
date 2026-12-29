from dataclasses import dataclass, field

import torch

GREEDY_BELOW_TEMPERATURE = 1e-5


@dataclass
class SamplingParams:
    """Per-request sampling settings (SPEC section 7)."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 256
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    ignore_eos: bool = False


def sample(
    logits_fp32: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> int:
    """Pick one token id from the logits of a single request (SPEC section 7 order)."""
    logits = logits_fp32.float()

    if logits.dim() == 2:
        if logits.shape[0] != 1:
            raise ValueError("Expected logits for a single request")
        logits = logits.squeeze(0)

    if logits.dim() != 1:
        raise ValueError("Expected 1D logits or batch size 1")

    if params.temperature < 0:
        raise ValueError("temperature cannot be negative")
    if not 0 < params.top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if params.temperature < GREEDY_BELOW_TEMPERATURE:
        return int(torch.argmax(logits).item())

    logits = logits / params.temperature

    if params.top_k > 0:
        k = min(params.top_k, logits.numel())
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        remove = cumulative > params.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False

        logits = logits.clone()
        logits[sorted_indices[remove]] = float("-inf")

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())
