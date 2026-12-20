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
from servellm.runtime import BLOCK_SIZE, allocate_kv_cache
from servellm.sampling import SamplingParams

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
def test_batch_matches_individual_generation(
    tiny_config,
    tiny_hf,
    prompt_length,
):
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


def test_early_stopping_does_not_change_other_request(
    tiny_config,
    tiny_hf,
    monkeypatch,
):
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


def test_failed_batch_allocation_releases_previous_requests(
    tiny_config,
    tiny_hf,
):
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()

    # Request 0 needs one block. Request 1 needs two.
    # The two-block pool can allocate request 0 but not request 1.
    prompts = [
        " ".join(map(str, range(1000, 1005))),
        " ".join(map(str, range(2000, 2017))),
    ]

    manager, pool, allocator, evictor = make_manager(num_blocks=2)
    kv_cache = allocate_kv_cache(
        model_config=tiny_config,
        num_blocks=2,
        block_size=BLOCK_SIZE,
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
    )

    with pytest.raises(RuntimeError, match="Insufficient KV cache capacity"):
        generate_batch(
            model,
            tokenizer,
            prompts,
            SamplingParams(temperature=0, max_tokens=8),
            manager,
            kv_cache,
        )

    # The first request must have been released when the second allocation
    # failed. The failed allocation itself must not have changed the pool.
    assert allocator.free_count() == pool.capacity()
    assert evictor.size() == 0

    for request_id in range(len(prompts)):
        with pytest.raises(RuntimeError):
            manager.block_table(request_id)


@pytest.mark.parametrize("prompt_length", [5, 16, 17, 40])
def test_batch_logits_match_individual_generation(
    tiny_config,
    tiny_hf,
    prompt_length,
    monkeypatch,
):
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

    original_sample = generation.sample

    def capture_sample(logits, sampling_params, generator, captured):
        captured.append(logits.detach().cpu().clone())

        token_id = original_sample(
            logits,
            sampling_params,
            generator,
        )

        # Prevent EOS from ending the comparison early.
        if token_id in tokenizer.stop_token_ids:
            return 0

        return token_id

    # Reference: run each request independently using M2 generation.
    reference_logits = []

    for prompt in prompts:
        captured = []

        def reference_sample(
            logits,
            sampling_params,
            generator,
            captured=captured,
        ):
            return capture_sample(
                logits,
                sampling_params,
                generator,
                captured,
            )

        monkeypatch.setattr(
            generation,
            "sample",
            reference_sample,
        )

        generate(
            model,
            tokenizer,
            prompt,
            params,
        )

        reference_logits.append(captured)

    # Candidate: run both requests together using paged KV cache.
    batch_captured = []

    def batch_sample(logits, sampling_params, generator):
        return capture_sample(
            logits,
            sampling_params,
            generator,
            batch_captured,
        )

    monkeypatch.setattr(
        generation,
        "sample",
        batch_sample,
    )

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

    # Both requests must remain active for all 32 sampling steps.
    assert len(batch_captured) == len(prompts) * params.max_tokens

    for request_id in range(len(prompts)):
        assert len(reference_logits[request_id]) == params.max_tokens

    # Compare each request independently at every generation step.
    for step in range(params.max_tokens):
        for request_id in range(len(prompts)):
            batch_index = step * len(prompts) + request_id

            torch.testing.assert_close(
                batch_captured[batch_index],
                reference_logits[request_id][step],
                rtol=0,
                atol=1e-4,
                msg=(
                    f"Logits differ for request {request_id} "
                    f"at generation step {step}, "
                    f"prompt length {prompt_length}"
                ),
            )


MIXED_LENGTHS = [5, 16, 17, 40]  # SPEC section 12: one batch, lengths around block boundaries


def test_mixed_length_batch_matches_individual_generation(tiny_config, tiny_hf, monkeypatch):
    """One batch of 5, 16, 17 and 40 tokens equals M2 per prompt (SPEC section 12, D-036).

    Identical token ids over 32 tokens and logits within 1e-4 at every step. The requests
    need 1, 1, 2 and 3 blocks, so block tables are padded with -1 and decode crosses a
    block boundary at different steps for each request.
    """
    model = tiny_model(tiny_config, tiny_hf)
    tokenizer = IdTokenizer()
    params = SamplingParams(temperature=0, max_tokens=32)
    prompts = [
        " ".join(map(str, range(1000 + 100 * i, 1000 + 100 * i + n)))
        for i, n in enumerate(MIXED_LENGTHS)
    ]

    original_sample = generation.sample

    def capturing(captured):
        def sample(logits, sampling_params, generator):
            captured.append(logits.detach().clone())
            token_id = original_sample(logits, sampling_params, generator)
            # Keep every request running for all 32 steps.
            return 0 if token_id in tokenizer.stop_token_ids else token_id

        return sample

    reference_logits, expected = [], []
    for prompt in prompts:
        captured = []
        monkeypatch.setattr(generation, "sample", capturing(captured))
        expected.append(generate(model, tokenizer, prompt, params))
        reference_logits.append(captured)

    batch_logits = []
    monkeypatch.setattr(generation, "sample", capturing(batch_logits))
    manager, pool, allocator, evictor = make_manager()
    actual = generate_batch(
        model, tokenizer, prompts, params, manager, make_paged_cache(model, tiny_config)
    )

    assert actual == expected
    assert len(batch_logits) == len(prompts) * params.max_tokens
    for step in range(params.max_tokens):
        for request_id in range(len(prompts)):
            torch.testing.assert_close(
                batch_logits[step * len(prompts) + request_id],
                reference_logits[request_id][step],
                rtol=0,
                atol=1e-4,
            )
    assert allocator.free_count() + evictor.size() == pool.capacity()


@pytest.mark.hf_weights
def test_real_model_batch_matches_individual_generation(weights_dir):
    """SPEC section 12: the M4b equivalence on the real model, three prompts, fp32 CPU."""
    import json
    from types import SimpleNamespace

    from servellm.config import EngineConfig
    from servellm.model.loader import load_model
    from servellm.tokenizer import Tokenizer

    tokenizer = Tokenizer(str(weights_dir))
    model = load_model(EngineConfig(model_path=str(weights_dir), device="cpu", num_blocks=256))
    model_config = SimpleNamespace(**json.loads((weights_dir / "config.json").read_text()))
    model_config.head_dim = model_config.hidden_size // model_config.num_attention_heads

    prompts = [
        "The capital of France is",
        "Write one sentence about the ocean.",
        "List three prime numbers greater than ten, separated by commas:",
    ]
    params = SamplingParams(temperature=0, max_tokens=32)
    expected = [generate(model, tokenizer, prompt, params) for prompt in prompts]

    manager, pool, allocator, evictor = make_manager()
    kv_cache = allocate_kv_cache(model_config, NUM_BLOCKS, BLOCK_SIZE, "cpu", torch.float32)
    actual = generate_batch(model, tokenizer, prompts, params, manager, kv_cache)

    assert actual == expected
    assert allocator.free_count() + evictor.size() == pool.capacity()
