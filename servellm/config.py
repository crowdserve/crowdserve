from dataclasses import dataclass


@dataclass
class EngineConfig:
    model_path: str
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = "main"

    device: str = "cuda"
    dtype: str | None = None

    max_model_len: int = 4096
    block_size: int = 16
    gpu_memory_fraction: float = 0.85
    num_blocks: int | None = None

    max_num_batched_tokens: int = 4096
    max_num_seqs: int = 64

    enable_prefix_caching: bool = True
    enable_reply_caching: bool = False
    enable_cuda_graphs: bool = True
    enable_shared_replies: bool = False

    seed: int = 0

    def __post_init__(self) -> None:
        if self.dtype is None:
            self.dtype = "bfloat16" if self.device == "cuda" else "float32"

        if self.max_num_batched_tokens < self.max_model_len:
            raise ValueError("max_num_batched_tokens must be >= max_model_len")

        if self.max_num_seqs < 1 or self.max_num_seqs > self.max_num_batched_tokens:
            raise ValueError("max_num_seqs must be in [1, max_num_batched_tokens]")

        if self.enable_reply_caching and not self.enable_prefix_caching:
            raise ValueError("enable_reply_caching needs enable_prefix_caching")

        if self.block_size != 16:
            raise ValueError("block_size must be 16")

        if self.device == "cpu" and self.num_blocks is None:
            raise ValueError("num_blocks must be specified when using CPU")
