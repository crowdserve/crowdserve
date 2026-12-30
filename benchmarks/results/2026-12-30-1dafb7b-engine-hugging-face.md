# Engine benchmark

- Commit: `1dafb7b`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 55.4 (55.7) |
| 8 | 402.0 (421.9) |
| 32 | 1,498.1 (1,522.2) |
| 64 | 2,718.0 (2,725.2) |
