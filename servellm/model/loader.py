import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from servellm.config import EngineConfig
from servellm.model.llama import LlamaModel

# Qwen2.5 differences from plain Llama that this model hard-codes (SPEC section 2, D-021).
EXPECTED_ROPE_THETA = 1_000_000.0


def _verify_qwen_specifics(model_config: SimpleNamespace, weights: dict) -> None:
    """Check config.json and the weights against what LlamaModel assumes."""
    problems = []

    if not getattr(model_config, "tie_word_embeddings", False):
        problems.append("tie_word_embeddings is not true")

    if float(getattr(model_config, "rope_theta", 0.0)) != EXPECTED_ROPE_THETA:
        problems.append(f"rope_theta is {getattr(model_config, 'rope_theta', None)}, expected 1e6")

    for name in ("q_proj", "k_proj", "v_proj"):
        if f"model.layers.0.self_attn.{name}.bias" not in weights:
            problems.append(f"{name} has no bias")

    if "model.layers.0.self_attn.o_proj.bias" in weights:
        problems.append("o_proj has a bias")

    if "lm_head.weight" in weights:
        problems.append("checkpoint has a separate lm_head.weight (embeddings not tied)")

    if problems:
        raise ValueError("Checkpoint does not match the Qwen2.5 layout: " + "; ".join(problems))


def load_model(config: EngineConfig) -> LlamaModel:
    model_dir = Path(config.model_path)

    with open(model_dir / "config.json", encoding="utf-8") as f:
        model_config = SimpleNamespace(**json.load(f))

    model_config.head_dim = model_config.hidden_size // model_config.num_attention_heads

    # Hub checkpoints store rope_theta at the top level; newer transformers versions save it
    # under rope_parameters.
    if getattr(model_config, "rope_theta", None) is None:
        rope_parameters = getattr(model_config, "rope_parameters", None) or {}
        model_config.rope_theta = rope_parameters.get("rope_theta")

    weight_files = sorted(model_dir.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No *.safetensors files in {model_dir}")

    weights: dict[str, torch.Tensor] = {}
    for path in weight_files:
        weights.update(load_file(str(path), device="cpu"))

    _verify_qwen_specifics(model_config, weights)

    model = LlamaModel(model_config)
    missing, unexpected = model.load_state_dict(weights, strict=False)

    # lm_head.weight is tied to the embedding, so it is the only key not in the checkpoint.
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise RuntimeError(f"Missing weights: {missing}\nUnexpected weights: {unexpected}")

    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32

    model = model.to(device=config.device, dtype=dtype)
    model.eval()

    return model
