from dataclasses import dataclass


@dataclass
class EngineConfig:
    # Model identification and location
    model_path: str
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = "main"

    # Execution settings
    device: str = "cuda"
    dtype: str | None = None

    # Model and memory limits
    max_model_len: int = 4096
    block_size: int = 16
    gpu_memory_fraction: float = 0.85
    num_blocks: int | None = None

    # Scheduling limits
    max_num_batched_tokens: int = 4096
    max_num_seqs: int = 64

    # Caching settings
    enable_prefix_caching: bool = True
    enable_reply_caching: bool = False

    # Reproducibility
    seed: int = 0

    def __post_init__(self) -> None:
        # Choose the default dtype based on the device.
        if self.dtype is None:
            self.dtype = "bfloat16" if self.device == "cuda" else "float32"

        if self.max_num_batched_tokens < self.max_model_len:
            raise ValueError("max_num_batched_tokens must be >= max_model_len")

        if self.block_size != 16:
            raise ValueError("block_size must be 16")

        if self.device == "cpu" and self.num_blocks is None:
            raise ValueError("num_blocks must be specified when using CPU")
