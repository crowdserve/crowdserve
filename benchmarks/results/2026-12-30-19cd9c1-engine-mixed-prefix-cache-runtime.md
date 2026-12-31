# Engine benchmark

- Commit: `19cd9c1`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Mixed prompt lengths

Mixed prompts (512 and 2048 tokens, 32 clients): token gap median 8.31 (8.32) ms, p99 74.00 (74.25) ms, 8.9 times the median. Asks for chunked prefill (more than 2 times): yes.

## Prefix cache

Prompts or shared prefixes of 1024 tokens, 16 output tokens. *pressure* has only 512 blocks.

| Scenario | Caching | TTFT p50 (ms) | TTFT p90 (ms) | Hit rate (%) | Reused tokens | Prompt tokens | Evictions | Output tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | off | 23.01 (23.17) | 23.18 (23.38) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 174.2 (174.5) |
| cold | on | 23.01 (23.08) | 23.27 (23.77) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 174.1 (174.4) |
| identical | off | 23.01 (23.06) | 23.34 (23.55) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 174.1 (174.5) |
| identical | on | 15.50 (15.81) | 15.92 (16.35) | 100 (100) | 16,128 (16,128) | 16,384 (16,384) | 0 (0) | 197.0 (197.3) |
| shared | off | 23.79 (23.91) | 24.05 (24.16) | 0 (0) | 0 (0) | 17,408 (17,408) | 0 (0) | 171.0 (171.3) |
| shared | on | 15.94 (16.35) | 16.38 (16.87) | 94 (94) | 15,360 (15,360) | 17,408 (17,408) | 0 (0) | 193.0 (194.1) |
| unrelated | off | 22.92 (23.00) | 23.13 (23.29) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 174.3 (174.5) |
| unrelated | on | 22.95 (23.00) | 23.16 (23.26) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 174.1 (174.3) |
| pressure | off | 23.00 (23.14) | 23.25 (23.49) | 0 (0) | 0 (0) | 131,072 (131,072) | 4,481 (4,929) | 174.1 (174.2) |
| pressure | on | 22.68 (22.77) | 23.13 (23.27) | 48 (58) | 58,512 (73,552) | 131,072 (131,072) | 3,977 (4,368) | 183.3 (186.9) |
| concurrent, empty cache | off | 432.68 (433.85) | 727.51 (728.53) | 0 (0) | 0 (0) | 34,816 (34,816) | 0 (0) | 579.6 (580.7) |
| concurrent, empty cache | on | 121.87 (122.35) | 121.92 (122.40) | 91 (91) | 29,696 (29,696) | 34,816 (34,816) | 0 (0) | 2,206.9 (2,209.0) |
| concurrent, warm cache | off | 433.39 (434.29) | 728.24 (730.04) | 0 (0) | 0 (0) | 34,816 (34,816) | 0 (0) | 579.1 (579.5) |
| concurrent, warm cache | on | 58.00 (58.53) | 58.05 (58.57) | 100 (100) | 32,768 (32,768) | 34,816 (34,816) | 0 (0) | 3,075.1 (3,079.5) |

## C++ and Python runtime

| Runtime | Allocate and free 64 blocks (per s) | Look up 64 cached blocks (per s) |
| --- | ---: | ---: |
| C++ | 410,232 (412,933) | 55,122 (55,161) |
| Python | 48,955 (48,958) | 1,305 (1,308) |

Peak GPU memory, reserved KV cache included: 18.8 GiB.
