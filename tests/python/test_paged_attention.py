import random
from dataclasses import fields, replace

import pytest
import torch
from test_engine import concurrent_prompts, make_engine
from test_generation import IdTokenizer
from test_step_attention import make_step

import servellm.engine as engine_module
import servellm.kernels.paged_attention as kernels
from servellm.config import EngineConfig
from servellm.engine import LLMEngine, generate
from servellm.generation import generate as m2_generate
from servellm.kernels.reference import paged_attention
from servellm.sampling import SamplingParams

pytestmark = pytest.mark.gpu


def to_cuda(step):
    q, key_cache, value_cache, metadata = step
    moved = {
        field.name: getattr(metadata, field.name).cuda()
        for field in fields(metadata)
        if isinstance(getattr(metadata, field.name), torch.Tensor)
    }
    return q.cuda(), key_cache.cuda(), value_cache.cuda(), replace(metadata, **moved)


def check_kernel(context_lens, seed, heads, head_dim, dtype, scale=None):
    scale = head_dim**-0.5 if scale is None else scale
    step = make_step([1] * len(context_lens), context_lens, seed, heads, head_dim, dtype)
    q, key_cache, value_cache, metadata = to_cuda(step)

    actual = kernels.triton_paged_attention_decode(q, key_cache, value_cache, metadata, scale)
    expected = paged_attention(q.float(), key_cache.float(), value_cache.float(), metadata, scale)

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    atol = 2e-4 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads", [(8, 8), (8, 4), (8, 2), (8, 1), (14, 2)])
@pytest.mark.parametrize("context_lens", [[1, 15, 16, 17], [31, 32, 33, 63, 64, 65]])
def test_kernel_matches_reference(context_lens, heads, dtype):
    check_kernel(context_lens, 42, heads, 64, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", range(10))
def test_kernel_matches_reference_on_random_batches(seed, dtype):
    rng = random.Random(seed)
    context_lens = [rng.randint(1, 1000) for _ in range(rng.randint(1, 48))]
    heads, head_dim = rng.choice([((14, 2), 64), ((4, 2), 16), ((6, 3), 24)])
    check_kernel(context_lens, seed, heads, head_dim, dtype)


def test_kernel_supports_another_scale():
    check_kernel([17, 33, 65], 123, (8, 2), 64, torch.float32, scale=0.17)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mixed_step_matches_reference(dtype):
    q, key_cache, value_cache, metadata = to_cuda(
        make_step([1, 1, 1, 9, 30], [40, 17, 1, 25, 30], 5, (14, 2), 64, dtype)
    )
    actual = kernels.step_attention(q, key_cache, value_cache, metadata, 0.125)
    expected = paged_attention(q.float(), key_cache.float(), value_cache.float(), metadata, 0.125)
    atol = 2e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=atol)


@pytest.fixture
def kernel_calls(monkeypatch):
    calls = []
    original = kernels.triton_paged_attention_decode

    def recording(q, *args):
        calls.append(len(q))
        return original(q, *args)

    monkeypatch.setattr(kernels, "triton_paged_attention_decode", recording)
    return calls


@pytest.mark.parametrize("with_triton", [True, False])
def test_engine_on_cuda_matches_m2(tiny_checkpoint, monkeypatch, kernel_calls, with_triton):
    if not with_triton:
        monkeypatch.setattr(kernels, "triton", None)
    params = SamplingParams(temperature=0, max_tokens=32)
    prompts = concurrent_prompts(12)
    cpu_model = make_engine(tiny_checkpoint).model
    expected = [m2_generate(cpu_model, IdTokenizer(), prompt, params) for prompt in prompts]

    config = EngineConfig(
        model_path=str(tiny_checkpoint),
        device="cuda",
        dtype="float32",
        gpu_memory_fraction=0.5,
        max_num_seqs=5,
    )
    engine = LLMEngine(config, tokenizer=IdTokenizer())

    assert generate(engine, prompts, params) == expected
    assert bool(kernel_calls) == with_triton


@pytest.mark.hf_weights
def test_real_model_kernel_matches_reference_in_bf16(weights_dir, monkeypatch, kernel_calls):
    prompts = ["The capital of France is", "Three prime numbers are", "Water boils at"]
    params = SamplingParams(temperature=0, max_tokens=100)
    config = EngineConfig(model_path=str(weights_dir), device="cuda", gpu_memory_fraction=0.5)
    engine = LLMEngine(config)
    original_sample = engine_module.sample

    def run(prompt):
        captured = []

        def sample(logits, sampling_params, generator):
            captured.append(logits.float().squeeze(0).cpu())
            return original_sample(logits, sampling_params, generator)

        monkeypatch.setattr(engine_module, "sample", sample)
        generate(engine, [prompt], params)
        return captured

    with_kernel = [run(prompt) for prompt in prompts]
    assert kernel_calls
    monkeypatch.setattr(kernels, "triton", None)
    with_reference = [run(prompt) for prompt in prompts]

    for kernel_steps, reference_steps in zip(with_kernel, with_reference, strict=True):
        for kernel_logits, reference_logits in zip(kernel_steps, reference_steps, strict=False):
            assert (kernel_logits - reference_logits).abs().max() <= 0.1
            if kernel_logits.argmax() != reference_logits.argmax():
                top = reference_logits.topk(2).values
                assert top[0] - top[1] < 0.1
                break
        else:
            assert len(kernel_steps) == len(reference_steps)
