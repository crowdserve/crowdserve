# Engine benchmark

- Commit: `2f87a3c`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Concurrency sweep

512 prompt tokens, 128 output tokens, 4 requests per client, one after another.

| Attention | Clients | TTFT p50 (ms) | TTFT p90 (ms) | TPOT p50 (ms) | TPOT p90 (ms) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| triton | 1 | 27.10 (27.40) | 27.26 (31.30) | 20.06 (20.52) | 20.13 (20.71) | 49.8 (50.6) |
| triton | 8 | 132.34 (135.00) | 132.75 (139.99) | 21.24 (21.56) | 21.60 (22.55) | 360.9 (367.1) |
| triton | 32 | 121.69 (122.21) | 372.12 (372.90) | 25.80 (26.03) | 25.86 (26.18) | 1,197.3 (1,213.6) |
| triton | 64 | 126.29 (126.71) | 739.09 (741.09) | 31.84 (31.97) | 32.01 (32.18) | 1,937.4 (1,969.5) |
| reference | 1 | 26.33 (26.59) | 26.87 (27.06) | 22.94 (23.22) | 23.03 (23.28) | 43.5 (43.8) |
| reference | 8 | 130.29 (131.44) | 131.41 (132.84) | 54.32 (56.42) | 55.87 (56.55) | 144.9 (147.6) |
| reference | 32 | 222.79 (223.96) | 461.15 (462.99) | 159.30 (160.18) | 161.59 (164.36) | 199.1 (200.7) |
| reference | 64 | 364.77 (373.21) | 1,189.66 (1,214.88) | 302.20 (311.27) | 306.32 (314.78) | 210.3 (211.2) |

Mixed prompts (512 and 2048 tokens, 32 clients): token gap median 22.91 (23.04) ms, p99 90.10 (90.31) ms, 3.9 times the median. Asks for chunked prefill (more than 2 times): yes.

Peak GPU memory, reserved KV cache included: 18.8 GiB.
