# Engine benchmark

- Commit: `c6acb41`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 55.3 (55.6) |
| 8 | 403.7 (407.9) |
| 32 | 1,461.6 (1,465.4) |
| 64 | 2,623.1 (2,628.8) |
