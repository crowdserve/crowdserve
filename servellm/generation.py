"""Interim generation helpers until the engine loop exists (SPEC section 9).

- `generate`: one prompt with the M2 contiguous KV cache (D-034, D-035).
- `generate_batch`: a static batch over the paged KV cache (M4b, D-036). Replaced by the
  engine loop in M7.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from servellm.runtime import (
    BLOCK_SIZE,
    ScheduledRequest,
    build_batch,
    to_model_inputs,
)
from servellm.sampling import SamplingParams, sample

if TYPE_CHECKING:
    from servellm._runtime import KVCacheManager
    from servellm.model.llama import LlamaModel
    from servellm.tokenizer import Tokenizer

PagedKVCache = list[tuple[torch.Tensor, torch.Tensor]]


def generate(model, tokenizer, prompt: str, params: SamplingParams) -> str:
    device = next(model.parameters()).device

    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device,
    )

    # One generator per request: seeded if given, else a random seed drawn once (SPEC section 7).
    generator = torch.Generator(device=device)
    if params.seed is None:
        generator.seed()
    else:
        generator.manual_seed(params.seed)

    generated_ids: list[int] = []

    model.eval()

    with torch.no_grad():
        max_seq_len = input_ids.shape[0] + params.max_tokens
        kv_cache = model.allocate_kv_cache(max_seq_len)

        prompt_len = input_ids.shape[0]
        positions = torch.arange(prompt_len, device=device)

        logits = model(
            input_ids,
            positions,
            kv_cache=kv_cache,
            attn_metadata={"cache_position": 0},
        )

        cache_position = prompt_len

        for step in range(params.max_tokens):
            token_id = sample(logits, params, generator)

            # A stop token ends the request and is not part of the text (SPEC section 8).
            if token_id in tokenizer.stop_token_ids:
                break

            generated_ids.append(token_id)

            # A stop string ends the request; it and everything after it are dropped.
            if params.stop:
                text = tokenizer.decode(generated_ids)
                cut = min(
                    (text.find(stop) for stop in params.stop if stop in text),
                    default=-1,
                )
                if cut != -1:
                    return text[:cut]

            if step == params.max_tokens - 1:
                break

            next_id = torch.tensor([token_id], dtype=torch.long, device=device)
            positions = torch.tensor([cache_position], device=device)

            logits = model(
                next_id,
                positions,
                kv_cache=kv_cache,
                attn_metadata={"cache_position": cache_position},
            )

            cache_position += 1

    return tokenizer.decode(generated_ids)


def generate_batch(
    model: LlamaModel,
    tokenizer: Tokenizer,
    prompts: list[str],
    params: SamplingParams,
    kv_cache_manager: KVCacheManager,
    kv_cache: PagedKVCache,
) -> list[str]:
    """Generate several prompts as one static batch over the paged KV cache (SPEC section 9).

    Request ids are 0 .. n-1 in prompt order. Step 1 prefills every request; each later step
    decodes one token per live request. After every forward the manager is told how many
    tokens each request has computed (D-031). Finished requests are freed at once; on an
    exception every request still allocated is freed. Every step holds only prefills or only
    decodes, so build_batch keeps the `live` order and logits row i belongs to live[i].
    """
    device = next(model.parameters()).device

    prompt_ids = [tokenizer.encode(prompt) for prompt in prompts]

    if params.max_tokens == 0:
        return [""] * len(prompts)

    request_ids = list(range(len(prompts)))
    prompt_lengths = [len(ids) for ids in prompt_ids]

    generators = []
    for _ in prompts:
        generator = torch.Generator(device=device)
        if params.seed is None:
            generator.seed()
        else:
            generator.manual_seed(params.seed)
        generators.append(generator)

    generated_ids: list[list[int]] = [[] for _ in prompts]
    results: list[str | None] = [None] * len(prompts)

    live = list(request_ids)
    allocated: list[int] = []

    def finish(request_id: int, text: str) -> None:
        results[request_id] = text
        kv_cache_manager.free_request(request_id)
        allocated.remove(request_id)

    model.eval()

    try:
        # Allocate all requests before the initial prefill.
        for request_id, ids in zip(request_ids, prompt_ids):
            allocated_successfully = kv_cache_manager.allocate_for_prefill(
                request_id,
                ids,
                [],
            )

            if not allocated_successfully:
                raise RuntimeError(f"Insufficient KV cache capacity for request {request_id}")

            allocated.append(request_id)

        if not live:
            return []

        # PREFILL: all requests are processed in one forward pass.
        prefill_requests = [
            ScheduledRequest(
                request_id=request_id,
                token_ids=prompt_ids[request_id],
                num_computed_tokens=0,
                is_prefill=True,
            )
            for request_id in live
        ]

        with torch.no_grad():
            scheduler_output = build_batch(
                kv_cache_manager,
                prefill_requests,
            )

            input_ids, positions, metadata = to_model_inputs(
                scheduler_output,
                device,
                BLOCK_SIZE,
            )

            logits = model(
                input_ids,
                positions,
                kv_cache=kv_cache,
                attn_metadata=metadata,
            )

            # The forward pass has computed every prompt token.
            for request_id in live:
                kv_cache_manager.register_completed_blocks(
                    request_id,
                    prompt_lengths[request_id],
                )

            next_live = []

            for row, request_id in enumerate(live):
                token_id = sample(
                    logits[row : row + 1],
                    params,
                    generators[request_id],
                )

                if token_id in tokenizer.stop_token_ids:
                    finish(request_id, "")
                    continue

                generated_ids[request_id].append(token_id)
                text = tokenizer.decode(generated_ids[request_id])

                if params.stop:
                    cut = min(
                        (text.find(stop) for stop in params.stop if stop in text),
                        default=-1,
                    )

                    if cut != -1:
                        finish(request_id, text[:cut])
                        continue

                if len(generated_ids[request_id]) >= params.max_tokens:
                    finish(request_id, text)
                    continue

                next_live.append(request_id)

            live = next_live

            # DECODE: process one previously sampled token per live request.
            while live:
                decode_requests = []

                for request_id in live:
                    if not kv_cache_manager.append_slot(request_id):
                        raise RuntimeError(
                            f"Insufficient KV cache capacity for request {request_id}"
                        )

                    decode_requests.append(
                        ScheduledRequest(
                            request_id=request_id,
                            token_ids=[generated_ids[request_id][-1]],
                            num_computed_tokens=(
                                prompt_lengths[request_id] + len(generated_ids[request_id]) - 1
                            ),
                            is_prefill=False,
                        )
                    )

                scheduler_output = build_batch(
                    kv_cache_manager,
                    decode_requests,
                )

                input_ids, positions, metadata = to_model_inputs(
                    scheduler_output,
                    device,
                    BLOCK_SIZE,
                )

                logits = model(
                    input_ids,
                    positions,
                    kv_cache=kv_cache,
                    attn_metadata=metadata,
                )

                # The decode forward has computed one additional token
                # for each request.
                for request_id in live:
                    computed_tokens = prompt_lengths[request_id] + len(generated_ids[request_id])

                    kv_cache_manager.register_completed_blocks(
                        request_id,
                        computed_tokens,
                    )

                next_live = []

                for row, request_id in enumerate(live):
                    token_id = sample(
                        logits[row : row + 1],
                        params,
                        generators[request_id],
                    )

                    if token_id in tokenizer.stop_token_ids:
                        finish(
                            request_id,
                            tokenizer.decode(generated_ids[request_id]),
                        )
                        continue

                    generated_ids[request_id].append(token_id)
                    text = tokenizer.decode(generated_ids[request_id])

                    if params.stop:
                        cut = min(
                            (text.find(stop) for stop in params.stop if stop in text),
                            default=-1,
                        )

                        if cut != -1:
                            finish(request_id, text[:cut])
                            continue

                    if len(generated_ids[request_id]) >= params.max_tokens:
                        finish(request_id, text)
                        continue

                    next_live.append(request_id)

                live = next_live

        return [text if text is not None else "" for text in results]

    finally:
        # Release any requests still allocated, including on exceptions.
        for request_id in reversed(allocated):
            kv_cache_manager.free_request(request_id)
