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

## Size

Lines are non-blank lines of the Python files in the installed package, without tests and third-party code; for CrowdServe also its C++ files. vLLM and SGLang have more code that is only installed in compiled form and is not counted.

| Engine | Installed (GB) | Without CUDA and PyTorch packages (GB) | Python packages | Lines of its own code |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | 6.13 | 0.39 | 67 | 4,800 |
| vLLM | 9.83 | 3.20 | 199 | 1,498,809 |
| SGLang | 10.19 | 3.46 | 206 | 1,851,877 |
| nano-vllm | 8.08 | 1.39 | 59 | 1,197 |
