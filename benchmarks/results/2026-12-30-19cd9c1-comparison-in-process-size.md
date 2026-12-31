# Comparison with other engines

- Commit: `19cd9c1`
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
| CrowdServe | 240.1 (240.5) | 1,484.2 (1,487.3) | 3,536.5 (3,558.7) | 4,771.7 (4,776.9) |
| nano-vllm | 284.6 (285.1) | 1,890.0 (1,900.8) | 4,980.4 (4,985.7) | 6,975.4 (6,979.9) |
| Hugging Face `generate()` | 51.7 (52.6) | 403.3 (418.0) | 1,513.6 (1,514.0) | 2,532.3 (2,577.4) |

Reply to "The capital of France is Paris. The capital of Germany is", 32 tokens:

- CrowdServe, temperature 0, first 32 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`
- nano-vllm, temperature 1.1e-10, first 32 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`
- Hugging Face `generate()`, temperature 0, first 32 tokens as greedy Hugging Face: `' Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Greece is Athens. The capital of the United Kingdom is London.'`

## Size

Lines are non-blank lines of the Python files in the installed package, without tests and third-party code; for CrowdServe also its C++ files. vLLM and SGLang have more code that is only installed in compiled form and is not counted.

| Engine | Installed (GB) | Without CUDA and PyTorch packages (GB) | Python packages | Lines of its own code |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | 6.13 | 0.39 | 67 | 4,800 |
| vLLM | 9.83 | 3.20 | 199 | 1,498,809 |
| SGLang | 10.19 | 3.46 | 206 | 1,851,877 |
| nano-vllm | 8.08 | 1.39 | 59 | 1,197 |
