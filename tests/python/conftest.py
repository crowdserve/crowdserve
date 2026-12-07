from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

# Tiny test model, SPEC section 2: random weights (seed 0), real vocabulary size.
TINY = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 128,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "tie_word_embeddings": True,
    "max_position_embeddings": 4096,
}

# Wider than Hugging Face's default init (0.02) so greedy output varies from token to token;
# with the default, a random tiny model repeats one token forever and comparisons say little.
INIT_STD = 0.2


@pytest.fixture(scope="session")
def tiny_config() -> SimpleNamespace:
    return SimpleNamespace(**TINY, head_dim=TINY["hidden_size"] // TINY["num_attention_heads"])


@pytest.fixture(scope="session")
def tiny_hf() -> Qwen2ForCausalLM:
    """Hugging Face's Qwen2 with random tiny weights: the reference for CPU tests."""
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**TINY, initializer_range=INIT_STD))
    return model.float().eval()


@pytest.fixture(scope="session")
def tiny_checkpoint(tiny_hf, tmp_path_factory):
    """The tiny model saved as config.json + *.safetensors, like a real checkpoint."""
    path = tmp_path_factory.mktemp("tiny_qwen")
    tiny_hf.save_pretrained(path, safe_serialization=True)
    return path
