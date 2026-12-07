import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from servellm.config import EngineConfig
from servellm.model.loader import load_model


def cpu_config(path) -> EngineConfig:
    return EngineConfig(model_path=str(path), device="cpu", num_blocks=256)


def test_loads_tiny_checkpoint_and_matches_hugging_face(tiny_checkpoint, tiny_hf):
    model = load_model(cpu_config(tiny_checkpoint))
    ids = torch.randint(0, 151936, (25,), generator=torch.Generator().manual_seed(4))

    with torch.no_grad():
        ours = model(ids, torch.arange(25))[0]
        reference = tiny_hf(ids[None]).logits[0, -1]

    assert next(model.parameters()).dtype == torch.float32
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert (ours - reference).abs().max().item() <= 1e-4


def copy_checkpoint(src, dst):
    shutil.copytree(src, dst)
    return dst


def edit_config(path, **changes):
    config = json.loads((path / "config.json").read_text())
    config.update(changes)
    (path / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize(
    "changes",
    [
        {"rope_theta": 10000.0, "rope_parameters": {"rope_theta": 10000.0}},
        {"tie_word_embeddings": False},
    ],
)
def test_rejects_config_that_differs_from_qwen(tiny_checkpoint, tmp_path, changes):
    path = copy_checkpoint(tiny_checkpoint, tmp_path / "ckpt")
    edit_config(path, **changes)

    with pytest.raises(ValueError):
        load_model(cpu_config(path))


def test_rejects_checkpoint_without_qkv_bias(tiny_checkpoint, tmp_path):
    path = copy_checkpoint(tiny_checkpoint, tmp_path / "ckpt")
    weights_file = next(path.glob("*.safetensors"))
    weights = load_file(str(weights_file))
    del weights["model.layers.0.self_attn.q_proj.bias"]
    save_file(weights, str(weights_file))

    with pytest.raises(ValueError):
        load_model(cpu_config(path))


def test_reads_sharded_checkpoints(tiny_checkpoint, tmp_path):
    path = copy_checkpoint(tiny_checkpoint, tmp_path / "ckpt")
    weights_file = next(path.glob("*.safetensors"))
    weights = load_file(str(weights_file))
    weights_file.unlink()

    names = sorted(weights)
    half = len(names) // 2
    save_file({n: weights[n] for n in names[:half]}, str(path / "model-00001-of-00002.safetensors"))
    save_file({n: weights[n] for n in names[half:]}, str(path / "model-00002-of-00002.safetensors"))

    load_model(cpu_config(path))


@pytest.mark.hf_weights
def test_real_model_logits_match_transformers(weights_dir):
    # SPEC section 12: fp32, max abs logit difference <= 1e-3, "The capital of France is".
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(weights_dir), local_files_only=True)
    ids = torch.tensor(tokenizer.encode("The capital of France is"))

    model = load_model(cpu_config(weights_dir))
    reference = AutoModelForCausalLM.from_pretrained(
        str(weights_dir), dtype=torch.float32, local_files_only=True
    ).eval()

    with torch.no_grad():
        ours = model(ids, torch.arange(len(ids)))[0]
        theirs = reference(ids[None]).logits[0, -1]

    assert (ours - theirs).abs().max().item() <= 1e-3
