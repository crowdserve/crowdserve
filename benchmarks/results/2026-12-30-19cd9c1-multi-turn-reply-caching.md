# Multi-turn chat, reply caching off and on

- Commit: `19cd9c1`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0
- Blocks: 96615, dtype `bfloat16`
- Workload: 32 users, 5 turns, max_tokens 128, seed 0
- Runs: 3 warm-ups, 5 measured
- Replies identical in both settings: 34.8%

| Measure | Off, median | Off, p90 | On, median | On, p90 |
|---|---:|---:|---:|---:|
| Time to first token, turn 1 (ms) | 21.6 | 23.3 | 22.5 | 23.2 |
| Time to first token, turn 2 (ms) | 22.7 | 23.1 | 22.2 | 22.6 |
| Time to first token, turn 3 (ms) | 23.1 | 23.3 | 22.2 | 23.2 |
| Time to first token, turn 4 (ms) | 22.7 | 23.0 | 22.3 | 22.5 |
| Time to first token, turn 5 (ms) | 21.8 | 22.0 | 22.1 | 22.9 |
| Time per output token (ms) | 5.79 | 5.96 | 5.76 | 6.01 |
| Output tokens per second | 587.8 | 645.3 | 581.4 | 648.1 |
| Prompt tokens computed | 27563 | 28994 | 13741 | 13851 |
| Prompt tokens reused | 85472 | 87360 | 99168 | 102688 |
| Evictions | 0 | 0 | 0 | 0 |
| Preemptions | 0 | 0 | 0 | 0 |
| Replies that encode to other tokens (%) | 5.6 | 10.0 | 6.9 | 10.6 |
| Median matching share of a reply (%) | 100.0 | 100.0 | 100.0 | 100.0 |

User messages are random tokens, so the replies and their mismatch rate are not typical of real chats.
