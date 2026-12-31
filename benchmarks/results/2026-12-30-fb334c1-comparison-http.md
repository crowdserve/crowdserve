# Comparison with other engines

- Commit: `fb334c1`
- GPU: NVIDIA A10, driver 620.70.10
- CPU: GenuineIntel family 6 model 106, 24 cores
- Same for all: Qwen2.5-0.5B-Instruct, `bfloat16`, at most 4096 tokens per request, 85% of the GPU memory, greedy, `ignore_eos`
- Runs: 3 warm-ups, 5 measured, seed 0
- CrowdServe environment: crowdserve 0.0.1, torch 2.16.0, triton 3.9.0, transformers 5.27.1
- vLLM environment: vllm 0.36.0, torch 2.14.0, triton 3.8.0, transformers 5.27.1
- SGLang environment: sglang 1.0.1, torch 2.15.0, triton 3.9.0, transformers 5.19.0
- nano-vllm environment: nano-vllm 0.2.0, torch 2.8.0, triton 3.4.0, transformers 5.27.1 (commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8`)

Values are the median over runs, with the p90 over runs in brackets.

## Over HTTP

*sweep*: 512 prompt tokens. *shared*: prompts share their first 1024 tokens and have 64 of their own; the shared part is new in every run. 128 output tokens, 4 requests per client, one after another.

| Engine | Workload | Clients | TTFT p50 (ms) | TTFT p90 (ms) | TPOT p50 (ms) | TPOT p90 (ms) | Output tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CrowdServe | sweep | 1 | 20.79 (21.06) | 22.04 (23.13) | 4.28 (4.29) | 4.30 (4.33) | 226.4 (226.8) |
| vLLM | sweep | 1 | 15.88 (16.66) | 16.23 (17.13) | 3.14 (3.15) | 3.15 (3.16) | 308.6 (309.0) |
| SGLang | sweep | 1 | 17.83 (18.44) | 18.40 (18.77) | 3.05 (3.05) | 3.05 (3.06) | 315.6 (316.1) |
| CrowdServe | sweep | 8 | 91.48 (91.93) | 93.44 (94.45) | 5.42 (5.43) | 5.89 (5.90) | 1,312.8 (1,314.3) |
| vLLM | sweep | 8 | 55.60 (57.48) | 73.09 (74.17) | 3.64 (3.68) | 3.84 (3.85) | 1,970.3 (1,970.5) |
| SGLang | sweep | 8 | 71.72 (76.99) | 75.71 (84.37) | 3.53 (3.65) | 3.79 (3.86) | 1,960.5 (1,965.4) |
| CrowdServe | sweep | 32 | 162.66 (163.25) | 259.60 (349.20) | 9.34 (9.37) | 9.76 (9.78) | 3,024.4 (3,055.9) |
| vLLM | sweep | 32 | 146.44 (151.82) | 216.77 (229.11) | 5.32 (5.36) | 5.97 (6.03) | 4,949.3 (4,964.7) |
| SGLang | sweep | 32 | 178.84 (189.03) | 261.10 (264.69) | 5.32 (5.37) | 5.91 (5.97) | 4,794.7 (4,868.8) |
| CrowdServe | sweep | 64 | 170.22 (174.39) | 489.33 (494.20) | 14.10 (14.29) | 14.51 (14.58) | 4,131.4 (4,173.9) |
| vLLM | sweep | 64 | 197.08 (227.05) | 376.51 (376.75) | 7.98 (8.15) | 8.74 (8.80) | 6,639.5 (6,672.9) |
| SGLang | sweep | 64 | 320.41 (337.94) | 500.97 (512.29) | 7.20 (7.29) | 8.62 (8.64) | 6,644.8 (6,678.3) |
| CrowdServe | shared | 32 | 61.56 (63.04) | 117.82 (120.37) | 9.10 (9.12) | 9.19 (9.72) | 3,347.9 (3,359.7) |
| vLLM | shared | 32 | 69.95 (70.61) | 82.50 (84.42) | 4.75 (4.75) | 4.87 (4.90) | 6,077.7 (6,092.7) |
| SGLang | shared | 32 | 147.08 (150.87) | 172.23 (206.74) | 4.64 (4.66) | 4.98 (5.03) | 5,532.8 (5,554.3) |

Replies without visible text count for tokens per second, not for TTFT and TPOT: CrowdServe 0, vLLM 0, SGLang 0.

Reply to "The capital of France is Paris. The capital of Germany is", 32 tokens:

- CrowdServe: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`
- vLLM: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of the United Kingdom is London. The capital of the United States is'`
- SGLang: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of the United Kingdom is London. The capital of the United States is'`
