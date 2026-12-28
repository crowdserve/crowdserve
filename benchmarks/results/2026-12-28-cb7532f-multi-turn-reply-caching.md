# Multi-turn chat, reply caching off and on

- Commit: `cb7532f`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0
- Blocks: 96626, dtype `bfloat16`
- Workload: 32 users, 5 turns, max_tokens 128, seed 0
- Runs: 3 warm-ups, 5 measured
- Replies identical in both settings: 26.0%

| Measure | Off, median | Off, p90 | On, median | On, p90 |
|---|---:|---:|---:|---:|
| Time to first token, turn 1 (ms) | 45.3 | 46.2 | 45.3 | 47.3 |
| Time to first token, turn 2 (ms) | 46.4 | 49.5 | 45.7 | 46.6 |
| Time to first token, turn 3 (ms) | 48.4 | 50.6 | 47.7 | 52.8 |
| Time to first token, turn 4 (ms) | 44.6 | 47.4 | 45.6 | 50.5 |
| Time to first token, turn 5 (ms) | 44.4 | 46.6 | 46.4 | 49.6 |
| Time per output token (ms) | 23.82 | 24.24 | 23.94 | 24.17 |
| Output tokens per second | 447.2 | 469.2 | 433.7 | 485.7 |
| Prompt tokens computed | 27927 | 29130 | 13597 | 14037 |
| Prompt tokens reused | 85888 | 87776 | 100560 | 102656 |
| Evictions | 0 | 0 | 0 | 0 |
| Preemptions | 0 | 0 | 0 | 0 |
| Replies that encode to other tokens (%) | 5.0 | 10.6 | 4.4 | 11.2 |
| Median matching share of a reply (%) | 100.0 | 100.0 | 100.0 | 100.0 |

User messages are random tokens, so the replies and their mismatch rate are not typical of real chats.
