import pytest
import torch
from servellm._runtime import (
    BlockAllocator,
    BlockPool,
    CacheEvictor,
    KVCacheManager,
    PrefixCache,
)
from test_generation import PROMPT_IDS, IdTokenizer, tiny_model

from servellm import generation
from servellm.generation import generate, generate_batch
from servellm.runtime import allocate_kv_cache
from servellm.sampling import SamplingParams

BLOCK_SIZE = 16
NUM_BLOCKS = 256
NAMESPACE_HASH = 123456789


def make_manager(num_blocks=NUM_BLOCKS):
    pool = BlockPool(num_blocks)
    allocator = BlockAllocator(pool)
    prefix_cache = PrefixCache(pool, NAMESPACE_HASH)
    evictor = CacheEvictor()

    manager = KVCacheManager(
        pool,
        allocator,
        prefix_cache,
        evictor,
        BLOCK_SIZE,
    )

    return manager, pool, allocator, evictor


def make_paged_cache(model, tiny_config):
    return allocate_kv_cache(
        model_config=tiny_config,
        num_blocks=NUM_BLOCKS,
        block_size=BLOCK_SIZE,
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
    )


@pytest.mark.parametrize("prompt_length", [5, 16, 17, 40])
def test_batch_matches_individual_generation(tiny_config, tiny_hf, prompt_length):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    prompts = [
        " ".join(map(str, range(1000, 1000 + prompt_length))),
        " ".join(map(str, range(2000, 2000 + prompt_length))),
    ]

    params = SamplingParams(
        temperature=0,
        max_tokens=32,
    )

    expected = [generate(model, tokenizer, prompt, params) for prompt in prompts]

    manager, _, _, _ = make_manager()
    kv_cache = make_paged_cache(model, tiny_config)

    actual = generate_batch(
        model,
        tokenizer,
        prompts,
        params,
        manager,
        kv_cache,
    )

    assert actual == expected


def test_early_stopping_does_not_change_other_request(tiny_config, tiny_hf, monkeypatch):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    prompts = [
        " ".join(map(str, PROMPT_IDS)),
        " ".join(map(str, range(2000, 2012))),
    ]

    params = SamplingParams(
        temperature=0,
        max_tokens=32,
    )

    expected_second = generate(
        model,
        tokenizer,
        prompts[1],
        params,
    )

    original_sample = generation.sample
    calls = 0

    def controlled_sample(logits, sampling_params, generator):
        nonlocal calls
        calls += 1

        # Force the first request to stop immediately.
        if calls == 1:
            return 151645

        return original_sample(logits, sampling_params, generator)

    monkeypatch.setattr(generation, "sample", controlled_sample)

    manager, _, _, _ = make_manager()
    kv_cache = make_paged_cache(model, tiny_config)

    actual = generate_batch(
        model,
        tokenizer,
        prompts,
        params,
        manager,
        kv_cache,
    )

    assert actual[0] == ""
    assert actual[1] == expected_second


def test_batch_releases_all_kv_blocks(tiny_config, tiny_hf):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    prompts = [
        " ".join(map(str, range(1000, 1005))),
        " ".join(map(str, range(2000, 2017))),
        " ".join(map(str, range(3000, 3040))),
    ]

    manager, pool, allocator, evictor = make_manager()
    kv_cache = make_paged_cache(model, tiny_config)

    generate_batch(
        model,
        tokenizer,
        prompts,
        SamplingParams(temperature=0, max_tokens=32),
        manager,
        kv_cache,
    )

    assert allocator.free_count() + evictor.size() == pool.capacity()

    # Every request must have been released.
    for request_id in range(len(prompts)):
        with pytest.raises(RuntimeError):
            manager.block_table(request_id)


def test_zero_max_tokens_returns_empty_outputs(tiny_config, tiny_hf):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    manager, pool, allocator, evictor = make_manager()
    kv_cache = make_paged_cache(model, tiny_config)

    actual = generate_batch(
        model,
        tokenizer,
        ["1000 1001", "2000 2001"],
        SamplingParams(temperature=0, max_tokens=0),
        manager,
        kv_cache,
    )

    assert actual == ["", ""]
    assert allocator.free_count() + evictor.size() == pool.capacity()


def test_batch_logits_match_individual_generation(tiny_config, tiny_hf, monkeypatch):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    prompts = [
        " ".join(map(str, range(1000, 1012))),
        " ".join(map(str, range(2000, 2017))),
    ]

    params = SamplingParams(temperature=0, max_tokens=8)
    original_sample = generation.sample

    # Avoid EOS terminating a request early, while preserving the
    # logits that are captured before sampling.
    def capture_sample(logits, sampling_params, generator, captured):
        captured.append(logits.detach().cpu().clone())
        token_id = original_sample(logits, sampling_params, generator)
        return 0 if token_id in tokenizer.stop_token_ids else token_id

    # Reference: generate each request independently.
    reference_logits = []

    for prompt in prompts:
        captured = []

        def reference_sample(logits, sampling_params, generator, captured=captured):
            return capture_sample(logits, sampling_params, generator, captured)

        monkeypatch.setattr(generation, "sample", reference_sample)

        generate(model, tokenizer, prompt, params)
        reference_logits.append(captured)

    # Candidate: generate all requests together.
    batch_captured = []

    def batch_sample(logits, sampling_params, generator):
        return capture_sample(logits, sampling_params, generator, batch_captured)

    monkeypatch.setattr(generation, "sample", batch_sample)

    manager, _, _, _ = make_manager()
    kv_cache = make_paged_cache(model, tiny_config)

    generate_batch(
        model,
        tokenizer,
        prompts,
        params,
        manager,
        kv_cache,
    )

    # Each generation step samples once per request.
    assert len(batch_captured) == len(prompts) * params.max_tokens

    for request_id in range(len(prompts)):
        assert len(reference_logits[request_id]) == params.max_tokens

    # Compare each request's logits at every generation step.
    for step in range(params.max_tokens):
        for request_id in range(len(prompts)):
            batch_index = step * len(prompts) + request_id

            torch.testing.assert_close(
                batch_captured[batch_index],
                reference_logits[request_id][step],
                rtol=0,
                atol=1e-4,
                msg=(f"Logits differ for request {request_id} at generation step {step}"),
            )
