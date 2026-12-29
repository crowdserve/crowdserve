# Engine benchmark

- Commit: `c92cdb8`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: unknown
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 56.2 (56.3) |
| 8 | 428.6 (430.5) |
| 32 | 1,518.3 (1,521.1) |
| 64 | 2,690.1 (2,696.6) |
