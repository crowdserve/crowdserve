# Comparison with other engines

- Commit: `0c4fc93`
- GPU: NVIDIA A10, driver 620.70.10
- CPU: GenuineIntel family 6 model 106, 24 cores
- Same for all: Qwen2.5-0.5B-Instruct, `bfloat16`, at most 4096 tokens per request, 85% of the GPU memory, greedy, `ignore_eos`
- Runs: 3 warm-ups, 5 measured, seed 0
- CrowdServe environment: crowdserve 0.0.1, torch 2.16.0, triton 3.9.0, transformers 5.27.1
- vLLM environment: vllm 0.36.0, torch 2.14.0, triton 3.8.0, transformers 5.27.1
- SGLang environment: sglang 1.0.1, torch 2.15.0, triton 3.9.0, transformers 5.19.0
- nano-vllm environment: nano-vllm 0.2.0, torch 2.8.0, triton 3.4.0, transformers 5.27.1 (commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8`)

Values are the median over runs, with the p90 over runs in brackets.

## A crowd asks at the same time

256 clients send one request each, over HTTP: 512 prompt tokens, 128 output tokens, new questions in every run, 5 runs after 1 that is not counted. In the last workload the requests arrive evenly spread over the time given.

| Engine | Settings | Different questions | Arrive within (s) | All replies complete (s) | TTFT p50 (ms) | TTFT p99 (ms) | Reply complete p50 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CrowdServe | default | 1 | 0 | 1.02 (1.05) | 421 (427) | 460 (468) | 0.98 (1.01) |
| CrowdServe | sharing off | 1 | 0 | 5.24 (5.35) | 2,074 (2,131) | 4,041 (4,142) | 3.32 (3.41) |
| vLLM | default | 1 | 0 | 1.76 (1.79) | 292 (341) | 510 (591) | 1.65 (1.75) |
| SGLang | default | 1 | 0 | 3.17 (3.21) | 339 (370) | 628 (668) | 3.12 (3.15) |
| CrowdServe | default | 20 | 0 | 1.46 (1.46) | 525 (607) | 566 (655) | 1.41 (1.42) |
| CrowdServe | sharing off | 20 | 0 | 5.85 (5.89) | 2,434 (2,468) | 4,584 (4,614) | 3.79 (3.83) |
| vLLM | default | 20 | 0 | 1.84 (1.89) | 389 (418) | 614 (623) | 1.80 (1.85) |
| SGLang | default | 20 | 0 | 3.33 (3.38) | 617 (641) | 817 (855) | 3.29 (3.34) |
| CrowdServe | default | 256 | 0 | 7.86 (7.92) | 3,307 (3,357) | 6,584 (6,640) | 5.20 (5.25) |
| CrowdServe | sharing off | 256 | 0 | 7.95 (7.99) | 3,360 (3,413) | 6,654 (6,708) | 5.25 (5.31) |
| vLLM | default | 256 | 0 | 4.57 (4.59) | 1,406 (1,411) | 3,436 (3,442) | 4.38 (4.40) |
| SGLang | default | 256 | 0 | 4.60 (4.68) | 1,168 (1,194) | 2,089 (2,158) | 4.55 (4.63) |
| CrowdServe | default | 1 | 1 | 1.62 (1.67) | 52 (77) | 160 (235) | 0.59 (0.65) |
| CrowdServe | sharing off | 1 | 1 | 5.76 (5.91) | 1,830 (1,917) | 3,593 (3,718) | 3.22 (3.33) |
| vLLM | default | 1 | 1 | 2.14 (2.15) | 65 (67) | 135 (138) | 1.59 (1.60) |
| SGLang | default | 1 | 1 | 3.55 (3.56) | 36 (36) | 83 (127) | 3.01 (3.02) |

The clients run in 4 processes. With a stand-in server that sends every token as its own event, as fast as it can, all replies are complete after 0.24 s, or 137,723 tokens per second.

- CrowdServe against vLLM, time until all replies are complete, with 1 and 20 different questions: -42% and -21%. At least 10% less in both cases (D-066): yes.
- CrowdServe against SGLang, time until all replies are complete, with 1 and 20 different questions: -68% and -56%. At least 10% less in both cases (D-066): yes.
- Replies without visible text, which have no TTFT: 0.
