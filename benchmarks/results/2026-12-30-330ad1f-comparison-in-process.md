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

## In process

All prompts are submitted together, 512 prompt tokens and 128 output tokens each. CrowdServe turns every token into text as it arrives; the other two return tokens, or text once at the end.

| Output tokens/s, by number of prompts | 1 | 8 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | 238.8 (240.0) | 1,488.2 (1,492.4) | 3,672.6 (3,684.0) | 4,899.0 (4,916.5) |
| nano-vllm | 289.2 (289.8) | 1,934.6 (1,935.0) | 5,123.1 (5,131.6) | 7,173.5 (7,195.6) |
| Hugging Face `generate()` | 55.8 (56.0) | 422.7 (427.0) | 1,535.0 (1,551.1) | 2,794.5 (2,797.8) |

Reply to "The capital of France is Paris. The capital of Germany is", 32 tokens:

- CrowdServe, temperature 0, first 32 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`
- nano-vllm, temperature 0.0001, first 19 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of the United Kingdom is London. The capital of the United States is'`
- Hugging Face `generate()`, temperature 0, first 32 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`
