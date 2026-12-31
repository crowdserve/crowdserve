import statistics

import pytest
import torch
from test_engine import concurrent_prompts
from test_generation import IdTokenizer
from test_sampling import replace_sampling
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoModelForCausalLM

from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine, generate
from crowdserve.model.llama import RMSNorm, RotaryEmbedding, apply_rotary
from crowdserve.model.loader import load_model
from crowdserve.sampling import SamplingParams
from crowdserve.sampling import sample as greedy_sample


def load(path, dtype):
    return load_model(EngineConfig(model_path=str(path), device="cpu", num_blocks=64, dtype=dtype))


def test_rotary_frequencies_keep_full_precision():
    exact = RotaryEmbedding(64)
    converted = RotaryEmbedding(64).to(torch.bfloat16)
    positions = torch.arange(4096)
    assert converted.inv_freq.dtype == torch.float32
    for a, b in zip(exact(positions), converted(positions), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [(), (2,)])
def test_rotation_matches_complex_multiplication(dtype, batch):
    generator = torch.Generator().manual_seed(0)
    positions = torch.tensor([0, 1, 7, 4095])
    rotary = RotaryEmbedding(16)
    q = torch.randn(*batch, 4, 6, 16, generator=generator).to(dtype)
    k = torch.randn(*batch, 4, 2, 16, generator=generator).to(dtype)
    angles = (positions.float()[:, None] * rotary.inv_freq).double()[:, None, :]
    turn = torch.polar(torch.ones_like(angles), angles)
    for x, result in zip((q, k), apply_rotary(q, k, *rotary(positions)), strict=True):
        first, second = x.double().chunk(2, dim=-1)
        expected = torch.complex(first, second) * turn
        expected = torch.cat((expected.real, expected.imag), dim=-1)
        assert (result.dtype, result.shape) == (dtype, x.shape)
        error = (result.double() - expected).abs().max().item()
        assert error <= 8 * torch.finfo(dtype).eps


class Recorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = []

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        self.operations.append(str(operation))
        return operation(*args, **(kwargs or {}))


def check_norm(device, dtype):
    generator = torch.Generator().manual_seed(0)
    norm = RMSNorm(64, eps=1e-2).to(device, dtype)
    norm.weight.data = torch.rand(64, generator=generator).to(device, dtype)
    x = (torch.randn(5, 64, generator=generator) * 0.1).to(device, dtype)
    exact = x.double()
    exact = norm.weight.double() * exact / (exact.pow(2).mean(-1, keepdim=True) + 1e-2).sqrt()
    with torch.no_grad(), Recorder() as recorder:
        result = norm(x)
    assert result.dtype == dtype
    assert torch.allclose(result.double(), exact, rtol=4 * torch.finfo(dtype).eps, atol=0)
    return recorder.operations


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_norm_matches_its_formula(dtype):
    check_norm("cpu", dtype)


def test_position_values_are_computed_once_per_step(tiny_checkpoint):
    model = load(tiny_checkpoint, "float32")
    with torch.no_grad(), Recorder() as recorder:
        model(torch.arange(1000, 1005), torch.arange(5))
    assert len(model.model.layers) == 2
    assert recorder.operations.count("aten.cos.default") == 1
    assert recorder.operations.count("aten.sin.default") == 1


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_norm_is_one_operation_on_cuda(dtype):
    assert check_norm("cuda", dtype) == ["aten._fused_rms_norm.default"]


@pytest.mark.parametrize("cached", [False, True])
def test_model_runs_in_bfloat16(tiny_checkpoint, cached):
    model, exact = load(tiny_checkpoint, "bfloat16"), load(tiny_checkpoint, "float32")
    ids = torch.arange(1000, 1040)
    with torch.no_grad():
        expected = exact(ids, torch.arange(40))
        if cached:
            cache = model.allocate_kv_cache(40)
            model(ids[:20], torch.arange(20), cache, {"cache_position": 0})
            logits = model(ids[20:], torch.arange(20, 40), cache, {"cache_position": 20})
        else:
            logits = model(ids, torch.arange(40))
    assert logits.dtype == torch.bfloat16
    assert (logits.float() - expected).abs().max() < 0.5


def check_error_against_hugging_face(path, prompts):
    model, exact = load(path, "bfloat16"), load(path, "float32")
    reference = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16).eval()
    ours, theirs = [], []
    with torch.no_grad():
        for ids in prompts:
            positions = torch.arange(len(ids))
            expected = exact(ids, positions)[0]
            ours.append((model(ids, positions)[0].float() - expected).abs().max().item())
            logits = reference(ids[None]).logits[0, -1].float()
            theirs.append((logits - expected).abs().max().item())
    print(f"largest logit error in bf16: ours {ours}, Hugging Face {theirs}")
    assert statistics.mean(ours) <= 1.5 * statistics.mean(theirs)


def random_prompts(count, length):
    generator = torch.Generator().manual_seed(0)
    return [torch.randint(0, 150000, (length,), generator=generator) for _ in range(count)]


def test_error_is_no_larger_than_hugging_face(tiny_checkpoint):
    check_error_against_hugging_face(tiny_checkpoint, random_prompts(8, 600))


def test_engine_runs_in_bfloat16(tiny_checkpoint, monkeypatch):
    first_logits = []

    def sample(logits, params, generator):
        first_logits.append(logits.float())
        return greedy_sample(logits, params, generator)

    replace_sampling(monkeypatch, sample)
    config = EngineConfig(
        model_path=str(tiny_checkpoint),
        device="cpu",
        dtype="bfloat16",
        num_blocks=24,
        max_num_seqs=8,
        enable_reply_caching=True,
    )
    engine = LLMEngine(config, tokenizer=IdTokenizer())
    prompts = concurrent_prompts(8)
    texts = generate(engine, prompts, SamplingParams(temperature=0, max_tokens=16))

    assert engine.kv_cache[0][0].dtype == torch.bfloat16
    assert all(texts)
    exact = load(tiny_checkpoint, "float32")
    for prompt, logits in zip(prompts, first_logits, strict=False):
        ids = torch.tensor(IdTokenizer().encode(prompt))
        with torch.no_grad():
            expected = exact(ids, torch.arange(len(ids)))
        assert (logits - expected).abs().max() < 0.5


@pytest.mark.hf_weights
def test_real_model_error_is_no_larger_than_hugging_face(weights_dir):
    check_error_against_hugging_face(weights_dir, random_prompts(4, 800))
