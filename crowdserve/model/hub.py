"""Finds the files of a model, in a folder or on the Hugging Face hub."""

import re
from pathlib import Path

from huggingface_hub import snapshot_download

from crowdserve.config import EngineConfig

HUB_NAME = re.compile(r"\w[\w.-]*/\w[\w.-]*")
FILES = ["*.json", "*.safetensors", "*.jinja", "merges.txt"]


def find_model(model: str) -> tuple[str, str]:
    """The folder with the model and the name it is served under.

    A folder is used as it is. Anything that looks like `owner/name` is downloaded, or taken from
    the cache of the hub if it is already there.
    """
    if Path(model).is_dir():
        return model, EngineConfig.model_id
    if not HUB_NAME.fullmatch(model):
        raise ValueError(f"the folder {model} does not exist")
    try:
        return snapshot_download(model, allow_patterns=FILES), model
    except Exception as exc:
        raise ValueError(f"cannot download {model} from the Hugging Face hub: {exc}") from exc
