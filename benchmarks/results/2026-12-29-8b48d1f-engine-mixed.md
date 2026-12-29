# Engine benchmark

- Commit: `8b48d1f`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Mixed prompt lengths

Mixed prompts (512 and 2048 tokens, 32 clients): token gap median 8.15 (8.17) ms, p99 78.73 (79.28) ms, 9.7 times the median. Asks for chunked prefill (more than 2 times): yes.
