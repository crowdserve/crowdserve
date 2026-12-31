import random
from dataclasses import fields, replace

import pytest
import torch
from test_engine import concurrent_prompts, make_engine
from test_generation import IdTokenizer
from test_prompt_attention import random_prompts
from test_sampling import replace_sampling
from test_step_attention import make_step
from transformers import AutoModelForCausalLM

import crowdserve.kernels.paged_attention as kernels
from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine, generate
from crowdserve.generation import generate as m2_generate
from crowdserve.kernels.reference import paged_attention
from crowdserve.sampling import SamplingParams
from crowdserve.sampling import sample as greedy_sample
from crowdserve.tokenizer import Tokenizer

pytestmark = pytest.mark.gpu


def tensors_to_cuda(record):
    moved = {
        field.name: getattr(record, field.name).cuda()
        for field in fields(record)
        if isinstance(getattr(record, field.name), torch.Tensor)
    }
    return replace(record, **moved)


def to_cuda(step):
    q, key_cache, value_cache, metadata = step
    groups = [tensors_to_cuda(group) for group in metadata.prompt_groups]
    metadata = replace(tensors_to_cuda(metadata), prompt_groups=groups)
    return q.cuda(), key_cache.cuda(), value_cache.cuda(), metadata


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", range(10))
def test_prompt_groups_match_reference_on_random_batches(seed, dtype):
    step = to_cuda(make_step(*random_prompts(seed), seed, (14, 2), 64, dtype))
    q, key_cache, value_cache, metadata = step
    actual = kernels.step_attention(q, key_cache, value_cache, metadata, 0.125)
    expected = paged_attention(q.float(), key_cache.float(), value_cache.float(), metadata, 0.125)
    assert actual.dtype == dtype
    atol = 2e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=atol)


def test_queries_may_be_a_slice_of_a_larger_tensor():
    q, key_cache, value_cache, metadata = to_cuda(
        make_step([1] * 5, [40, 17, 1, 25, 30], 5, (14, 2), 64, torch.float32)
    )
    sliced = torch.cat((q, torch.full_like(q[:, :2], 9.0)), dim=1)[:, :14]
    assert not sliced.is_contiguous()
    expected = kernels.triton_paged_attention_decode(q, key_cache, value_cache, metadata, 0.125)
    actual = kernels.triton_paged_attention_decode(sliced, key_cache, value_cache, metadata, 0.125)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


def forced_logits(engine, monkeypatch, prompts, replies=None) -> tuple[list, list]:
    steps, chosen = [], []

    def sample(logits, params, generator):
        steps[-1].append(logits.float().squeeze(0).cpu())
        token_id = greedy_sample(logits, params, generator)
        if replies is not None:
            token_id = replies[len(steps) - 1][len(steps[-1]) - 1]
        chosen[-1].append(token_id)
        return token_id

    with monkeypatch.context() as patch:
        replace_sampling(patch, sample)
        for prompt in prompts:
            steps.append([])
            chosen.append([])
            generate(engine, [prompt], SamplingParams(temperature=0, max_tokens=100))
    return [torch.stack(logits) for logits in steps], chosen


def hugging_face_logits(path, device, prompts, replies) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16).to(device).eval()
    steps = []
    with torch.no_grad():
        for prompt, reply in zip(prompts, replies, strict=True):
            output = model(torch.tensor([prompt], device=device), use_cache=True)
            logits = [output.logits[0, -1].float().cpu()]
            for token_id in reply[:-1]:
                token = torch.tensor([[token_id]], device=device)
                output = model(token, past_key_values=output.past_key_values, use_cache=True)
                logits.append(output.logits[0, -1].float().cpu())
            steps.append(torch.stack(logits))
    return steps


def error_by_step(logits, exact) -> torch.Tensor:
    return torch.cat([(a - b).abs().amax(-1) for a, b in zip(logits, exact, strict=True)])


@pytest.mark.hf_weights
def test_real_model_kernel_is_as_exact_as_the_reference_in_bf16(
    weights_dir, monkeypatch, kernel_calls
):
    prompts = ["The capital of France is", "Three prime numbers are", "Water boils at"]

    def run(dtype, with_triton, replies=None):
        config = EngineConfig(
            model_path=str(weights_dir), device="cuda", dtype=dtype, num_blocks=64
        )
        with monkeypatch.context() as patch:
            if not with_triton:
                patch.setattr(kernels, "triton", None)
            return forced_logits(LLMEngine(config), monkeypatch, prompts, replies)

    exact, replies = run("float32", with_triton=False)
    assert not kernel_calls
    reference, _ = run("bfloat16", with_triton=False, replies=replies)
    kernel, _ = run("bfloat16", with_triton=True, replies=replies)
    assert kernel_calls

    encode = Tokenizer(str(weights_dir)).encode
    hugging_face = hugging_face_logits(
        weights_dir, "cuda", [encode(prompt) for prompt in prompts], replies
    )

    runs = {"kernel": kernel, "reference": reference, "Hugging Face": hugging_face}
    errors = {name: error_by_step(logits, exact) for name, logits in runs.items()}
    for name, error in errors.items():
        print(
            f"logit error in bf16, {name}: largest {error.max():.3f} at step {error.argmax()}, "
            f"median {error.median():.3f}, {len(error)} steps"
        )
    kernel_error = errors["kernel"].max().item()
    assert kernel_error <= 1.5 * errors["reference"].max().item()

    for kernel_logits, exact_logits in zip(kernel, exact, strict=True):
        top = exact_logits.topk(2, dim=-1)
        clear = top.values[:, 0] - top.values[:, 1] > 2 * kernel_error
        assert torch.equal(kernel_logits.argmax(-1)[clear], top.indices[clear, 0])
