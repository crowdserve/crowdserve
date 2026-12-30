# Engine benchmark

- Commit: `1dafb7b`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Mixed prompt lengths

Mixed prompts (512 and 2048 tokens, 32 clients): token gap median 8.11 (8.14) ms, p99 72.52 (72.70) ms, 8.9 times the median. Asks for chunked prefill (more than 2 times): yes.
