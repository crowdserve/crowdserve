# Engine benchmark

- Commit: `363e5ee`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 52.7 (54.9) |
| 8 | 400.1 (405.2) |
| 32 | 1,472.6 (1,517.0) |
| 64 | 2,678.6 (2,695.4) |
