import torch

from crowdserve.sampling import SamplingParams, sample


def generate(model, tokenizer, prompt: str, params: SamplingParams) -> str:
    device = next(model.parameters()).device

    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device,
    )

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

            if token_id in tokenizer.stop_token_ids:
                break

            generated_ids.append(token_id)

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
