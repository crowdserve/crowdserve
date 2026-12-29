# Engine benchmark

- Commit: `f0c8a39`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

## Hugging Face `generate()`

| Batch | Output tokens/s |
| ---: | ---: |
| 1 | 53.3 (54.3) |
| 8 | 426.6 (428.9) |
| 32 | 1,453.8 (1,458.8) |
| 64 | 2,588.0 (2,592.8) |

## Prefix cache

Prompts or shared prefixes of 1024 tokens, 16 output tokens. *pressure* has only 512 blocks.

| Scenario | Caching | TTFT p50 (ms) | TTFT p90 (ms) | Hit rate (%) | Reused tokens | Prompt tokens | Evictions | Output tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | off | 30.54 (30.66) | 30.93 (32.56) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 49.8 (50.9) |
| cold | on | 30.50 (30.62) | 30.71 (31.03) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 50.2 (51.2) |
| identical | off | 30.38 (30.65) | 30.75 (31.50) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 50.4 (51.3) |
| identical | on | 25.61 (26.27) | 26.26 (26.92) | 100 (100) | 16,128 (16,128) | 16,384 (16,384) | 0 (0) | 50.5 (51.4) |
| shared | off | 31.56 (31.77) | 31.82 (32.12) | 0 (0) | 0 (0) | 17,408 (17,408) | 0 (0) | 50.3 (51.1) |
| shared | on | 25.18 (26.02) | 25.73 (32.09) | 94 (94) | 15,360 (15,360) | 17,408 (17,408) | 0 (0) | 51.3 (52.2) |
| unrelated | off | 30.40 (30.47) | 30.78 (32.07) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 50.6 (51.4) |
| unrelated | on | 30.28 (30.62) | 30.65 (31.13) | 0 (0) | 0 (0) | 16,384 (16,384) | 0 (0) | 50.7 (51.3) |
| pressure | off | 30.37 (30.91) | 30.74 (32.22) | 0 (0) | 0 (0) | 131,072 (131,072) | 4,481 (4,929) | 50.6 (50.9) |
| pressure | on | 30.14 (30.33) | 30.72 (30.90) | 48 (58) | 58,512 (73,552) | 131,072 (131,072) | 3,977 (4,368) | 50.4 (51.3) |
| concurrent, empty cache | off | 564.29 (567.98) | 951.69 (957.55) | 0 (0) | 0 (0) | 34,816 (34,816) | 0 (0) | 379.5 (384.3) |
| concurrent, empty cache | on | 349.94 (354.79) | 349.99 (354.83) | 91 (91) | 29,696 (29,696) | 34,816 (34,816) | 0 (0) | 753.6 (758.6) |
| concurrent, warm cache | off | 565.85 (566.96) | 955.24 (955.47) | 0 (0) | 0 (0) | 34,816 (34,816) | 0 (0) | 378.6 (384.5) |
| concurrent, warm cache | on | 283.94 (284.73) | 284.00 (284.78) | 100 (100) | 32,768 (32,768) | 34,816 (34,816) | 0 (0) | 826.5 (844.6) |

## C++ and Python runtime

| Runtime | Allocate and free 64 blocks (per s) | Look up 64 cached blocks (per s) |
| --- | ---: | ---: |
| C++ | 340,498 (341,882) | 54,523 (55,236) |
| Python | 45,633 (45,690) | 1,286 (1,290) |

Peak GPU memory, reserved KV cache included: 18.8 GiB.
