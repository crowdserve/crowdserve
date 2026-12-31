# Routing policies in multi-turn chat

- Commit: `19cd9c1`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0
- Replicas: 2, all on this machine
- Workload: 32 users, 5 turns, max_tokens 128, seed 0
- Runs: 1 warm-ups, 5 measured

Values are the median over runs, with the p90 over runs in brackets.

| Policy | Reply caching | TTFT p50 (ms) | TTFT p90 (ms) | Output tokens/s | Prompt tokens cached (%) | Stale routing (%) |
|---|---|---:|---:|---:|---:|---:|
| round-robin | off | 39.2 (39.8) | 45.8 (48.3) | 520.8 (620.6) | 61.7 (64.2) | n/a |
| round-robin | on | 38.2 (39.0) | 44.2 (44.5) | 522.1 (602.9) | 71.8 (72.4) | n/a |
| least-loaded | off | 39.6 (40.8) | 47.3 (48.5) | 516.5 (618.5) | 62.5 (63.9) | n/a |
| least-loaded | on | 38.8 (39.3) | 44.7 (45.6) | 523.0 (591.6) | 73.8 (74.7) | n/a |
| prefix-aware | off | 36.1 (39.8) | 45.2 (46.6) | 530.2 (608.1) | 75.2 (75.5) | 0.0 (0.0) |
| prefix-aware | on | 35.5 (37.1) | 44.1 (44.5) | 532.1 (621.6) | 87.4 (87.8) | 0.0 (0.0) |

Time to first token (p50, ms) by turn:

| Policy | Reply caching | 1 | 2 | 3 | 4 | 5 |
|---|---|---:|---:|---:|---:|---:|
| round-robin | off | 36.7 (38.9) | 38.3 (38.6) | 40.0 (40.9) | 41.6 (42.1) | 40.9 (41.9) |
| round-robin | on | 36.6 (37.3) | 37.9 (39.5) | 38.2 (40.2) | 38.8 (40.9) | 39.3 (40.2) |
| least-loaded | off | 37.0 (38.1) | 38.4 (39.9) | 40.1 (41.1) | 41.6 (42.4) | 41.4 (42.9) |
| least-loaded | on | 36.9 (39.4) | 37.7 (40.8) | 39.1 (39.8) | 39.9 (40.0) | 39.2 (40.3) |
| prefix-aware | off | 31.6 (32.9) | 34.1 (40.6) | 38.3 (39.9) | 39.1 (40.7) | 39.4 (41.2) |
| prefix-aware | on | 31.3 (34.2) | 34.1 (36.5) | 37.2 (39.0) | 36.3 (38.4) | 38.8 (40.1) |

| Policy | Reply caching | Requests per replica | Routes |
|---|---|---|---|
| round-robin | off | 0: 400, 1: 400 | round-robin: 800 |
| round-robin | on | 0: 400, 1: 400 | round-robin: 800 |
| least-loaded | off | 0: 436, 1: 364 | load: 800 |
| least-loaded | on | 0: 434, 1: 366 | load: 800 |
| prefix-aware | off | 0: 598, 1: 202 | load: 5, override: 15, prefix: 780 |
| prefix-aware | on | 0: 572, 1: 228 | load: 5, override: 13, prefix: 782 |
