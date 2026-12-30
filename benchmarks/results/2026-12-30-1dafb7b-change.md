# Before and after a change

- Commit: `1dafb7b`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 1 warm-ups, 3 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

Before: `1939f1d`. After: `1dafb7b`.

Order: before, after, after, before, all on one machine, each in a new process with its own warm-ups. The runs of the two rounds of a version are combined.

512 prompt tokens, 128 output tokens, 4 requests per client, one after another.

## TPOT p50 (ms)

| Clients | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 1 | 4.07 (4.08) | 4.07 (4.13) | -0.1% |
| 8 | 4.79 (4.80) | 4.84 (4.85) | +1.0% |
| 32 | 9.14 (9.16) | 8.27 (8.29) | -9.5% |
| 64 | 14.76 (14.79) | 12.66 (12.70) | -14.2% |

## TTFT p50 (ms)

| Clients | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 1 | 20.48 (20.80) | 17.44 (19.85) | -14.9% |
| 8 | 115.28 (117.25) | 73.53 (73.68) | -36.2% |
| 32 | 105.99 (107.29) | 75.87 (76.47) | -28.4% |
| 64 | 108.99 (110.09) | 75.87 (76.07) | -30.4% |

## Output tokens/s

| Clients | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 1 | 238.1 (239.1) | 239.7 (240.3) | +0.7% |
| 8 | 1,413.5 (1,417.5) | 1,486.3 (1,489.2) | +5.2% |
| 32 | 3,220.8 (3,239.9) | 3,618.7 (3,634.7) | +12.4% |
| 64 | 4,107.7 (4,145.1) | 4,837.7 (4,850.3) | +17.8% |

## Rule (D-053)

- TPOT at 32 clients at least 5% lower: yes.
- More than 5% worse: none.
- Keep the change: **yes**.
