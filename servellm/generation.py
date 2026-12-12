"""Interim M1 generate loop (no KV cache), D-034.

SPEC section 9's `servellm.engine.generate(engine, prompts, params)` needs the
LLMEngine, which arrives with the engine loop. Until then this helper runs one
prompt through the model directly, recomputing the whole sequence every step.
"""

import torch

from servellm.sampling import SamplingParams, sample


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
        # Allocate enough cache space for the prompt and generated tokens.
        max_seq_len = input_ids.shape[0] + params.max_tokens
        kv_cache = model.allocate_kv_cache(max_seq_len)

        # PREFILL: process the entire prompt exactly once.
        prompt_len = input_ids.shape[0]
        positions = torch.arange(prompt_len, device=device)

        logits = model(
            input_ids,
            positions,
            kv_cache=kv_cache,
            attn_metadata={"cache_position": 0},
        )

        # The cache now contains the prompt's K and V.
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
                    (text.find(s) for s in params.stop if s in text),
                    default=-1,
                )
                if cut != -1:
                    return text[:cut]

            # No need to decode another token after the final output token.
            if step == params.max_tokens - 1:
                break

            # DECODE: process only the newest generated token.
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
