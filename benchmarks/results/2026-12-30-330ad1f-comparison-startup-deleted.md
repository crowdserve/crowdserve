# Comparison with other engines

- Commit: `330ad1f`
- GPU: NVIDIA A10, driver 620.70.10
- CPU: GenuineIntel family 6 model 106, 24 cores
- Same for all: Qwen2.5-0.5B-Instruct, `bfloat16`, at most 4096 tokens per request, 85% of the GPU memory, greedy, `ignore_eos`
- Runs: 3 warm-ups, 5 measured, seed 0
- CrowdServe environment: crowdserve 0.0.1, torch 2.16.0, triton 3.9.0, transformers 5.27.1
- vLLM environment: vllm 0.36.0, torch 2.14.0, triton 3.8.0, transformers 5.27.1
- SGLang environment: sglang 1.0.1, torch 2.15.0, triton 3.9.0, transformers 5.19.0
- nano-vllm environment: nano-vllm 0.2.0, torch 2.8.0, triton 3.4.0, transformers 5.27.1 (commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8`)

Values are the median over runs, with the p90 over runs in brackets.

## Startup, compile caches deleted before every start

Seconds from starting the server to the first token of a 16-token prompt, 5 starts after one that is not counted.

| Engine | Settings | Seconds |
| --- | --- | ---: |
| CrowdServe | default | 9.1 (9.2) |
| vLLM | default | 158.7 (166.5) |
| SGLang | default | 101.8 (104.6) |
| CrowdServe | `--no-cuda-graphs` | 7.4 (7.8) |
| vLLM | `--enforce-eager` | 121.4 (121.7) |
| SGLang | `--disable-decode-cuda-graph --disable-prefill-cuda-graph` | 99.2 (100.0) |
