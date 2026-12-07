import os
from pathlib import Path

import pytest
import torch

# D-033: tests marked hf_weights read the real Qwen2.5-0.5B-Instruct checkpoint from the
# directory in SERVELLM_WEIGHTS and are skipped when it is unset (as in CI).
WEIGHTS_ENV = "SERVELLM_WEIGHTS"
TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    skip_weights = pytest.mark.skip(reason=f"set {WEIGHTS_ENV} to the Qwen2.5 checkpoint directory")
    has_cuda = torch.cuda.is_available()
    has_weights = bool(os.environ.get(WEIGHTS_ENV))

    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(skip_gpu)
        if "hf_weights" in item.keywords and not has_weights:
            item.add_marker(skip_weights)


@pytest.fixture(scope="session")
def weights_dir() -> Path:
    """The real checkpoint directory (only reached by hf_weights tests)."""
    return Path(os.environ[WEIGHTS_ENV])


@pytest.fixture(scope="session")
def tokenizer_dir() -> Path:
    """Tokenizer files: the checkpoint directory if set, else the cached Hugging Face files.

    CI downloads only the tokenizer files into the Hugging Face cache (SPEC section 12).
    Without either, the test is skipped.
    """
    if os.environ.get(WEIGHTS_ENV):
        return Path(os.environ[WEIGHTS_ENV])

    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo_id=TOKENIZER_REPO, allow_patterns=TOKENIZER_FILES, local_files_only=True
            )
        )
    except (OSError, ValueError):
        pytest.skip(f"no cached Qwen2.5 tokenizer files and {WEIGHTS_ENV} is unset")
