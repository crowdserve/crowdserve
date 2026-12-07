import json
from pathlib import Path

from transformers import AutoTokenizer


class Tokenizer:
    """Wraps the Hugging Face tokenizer in `model_path` (SPEC section 8)."""

    def __init__(self, model_path: str):
        model_dir = Path(model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

        with open(model_dir / "generation_config.json", encoding="utf-8") as f:
            generation_config = json.load(f)

        # Stop tokens come from generation_config.json; tests check them against SPEC section 8.
        eos = generation_config.get("eos_token_id")
        self.stop_token_ids: set[int] = {eos} if isinstance(eos, int) else set(eos or [])

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=True)

    def apply_chat(self, messages: list[dict]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        # Newer transformers versions may return a BatchEncoding instead of a list.
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
