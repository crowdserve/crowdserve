# Engine benchmark

- Commit: `9b885a9`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 57.3 (57.8) |
| 8 | 437.8 (442.0) |
| 32 | 1,544.4 (1,561.5) |
| 64 | 2,672.9 (2,679.6) |
