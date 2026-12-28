# Routing policies in multi-turn chat

- Commit: `cb7532f`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0
- Replicas: 2, all on this machine
- Workload: 32 users, 5 turns, max_tokens 128, seed 0
- Runs: 3 warm-ups, 5 measured

Values are the median over runs, with the p90 over runs in brackets.

| Policy | Reply caching | TTFT p50 (ms) | TTFT p90 (ms) | Output tokens/s | Prompt tokens cached (%) | Stale routing (%) |
|---|---|---:|---:|---:|---:|---:|
| round-robin | off | 61.6 (62.6) | 71.3 (73.0) | 435.9 (470.3) | 62.9 (63.3) | n/a |
| round-robin | on | 61.8 (63.4) | 71.8 (73.5) | 424.8 (472.5) | 71.8 (72.2) | n/a |
| least-loaded | off | 62.5 (63.0) | 73.6 (75.4) | 430.6 (468.3) | 61.6 (63.7) | n/a |
| least-loaded | on | 60.9 (62.8) | 71.2 (73.5) | 462.6 (476.9) | 72.3 (73.1) | n/a |
| prefix-aware | off | 62.5 (65.6) | 76.9 (81.2) | 431.8 (447.8) | 75.3 (75.8) | 0.0 (0.0) |
| prefix-aware | on | 61.0 (61.3) | 72.5 (75.2) | 444.4 (475.2) | 87.2 (87.8) | 0.0 (0.0) |

Time to first token (p50, ms) by turn:

| Policy | Reply caching | 1 | 2 | 3 | 4 | 5 |
|---|---|---:|---:|---:|---:|---:|
| round-robin | off | 57.6 (61.6) | 60.3 (60.7) | 60.9 (65.1) | 62.4 (65.8) | 63.2 (65.6) |
| round-robin | on | 57.2 (60.6) | 61.3 (66.3) | 64.4 (65.1) | 62.5 (63.9) | 62.4 (65.5) |
| least-loaded | off | 56.7 (59.7) | 61.1 (63.8) | 64.6 (65.6) | 63.9 (65.9) | 62.6 (63.7) |
| least-loaded | on | 55.6 (60.3) | 62.6 (63.2) | 64.1 (65.9) | 62.0 (63.8) | 61.2 (62.4) |
| prefix-aware | off | 56.8 (60.2) | 61.5 (63.1) | 65.2 (67.8) | 64.8 (72.0) | 64.6 (65.5) |
| prefix-aware | on | 56.5 (59.0) | 60.0 (61.8) | 62.5 (63.3) | 63.5 (66.6) | 60.9 (62.6) |

| Policy | Reply caching | Requests per replica | Routes |
|---|---|---|---|
| round-robin | off | 0: 400, 1: 400 | round-robin: 800 |
| round-robin | on | 0: 400, 1: 400 | round-robin: 800 |
| least-loaded | off | 0: 423, 1: 377 | load: 800 |
| least-loaded | on | 0: 409, 1: 391 | load: 800 |
| prefix-aware | off | 0: 453, 1: 347 | load: 5, override: 11, prefix: 784 |
| prefix-aware | on | 0: 486, 1: 314 | load: 5, override: 19, prefix: 776 |
