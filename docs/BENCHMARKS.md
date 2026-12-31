# Benchmarks

All engines ran on NVIDIA A10 GPUs with the same model and prompts: `bfloat16`, greedy, 85% of the GPU memory, everything else at each engine's default. The versions are vLLM 0.36.0, SGLang 1.0.1 and nano-vllm at `bb823b3`. Speeds are medians over 3 repeats, each with newly started servers and new prompts. The best median is bold. Every result is listed, including the ones CrowdServe loses.

The [full report](../benchmarks/results/2026-12-30-19cd9c1-suite.md) has the lowest and highest value of each number, more percentiles, and the rules for our claims, which were fixed before the run. During that run shared replies were still on by default. Apart from the crowd test, all prompts of the speed tests are different, so there was nothing to share.

## Quality

All 1,319 test questions of GSM8K (grade school math), 64 at a time, without examples in the prompt.

|  | Right answers | Share | Difference to Hugging Face, 95% interval |
| --- | ---: | ---: | ---: |
| CrowdServe | 656 | 49.7% | -1.2 to +2.0 points |
| vLLM | 651 | 49.4% | -1.6 to +1.6 points |
| SGLang | 635 | 48.1% | -2.8 to +0.4 points |
| Hugging Face `generate()` | 651 | 49.4% |  |

The differences are within what chance explains. The texts are not equal word for word: about a third of the replies of each engine are identical to those of Hugging Face, because tiny rounding differences can change a word in a long text.

## Startup

![Seconds from starting the server to the first token. First start: CrowdServe 9.5, vLLM 168.1, SGLang 106.8. Later starts: CrowdServe 8.8, vLLM 45.2, SGLang 38.1.](images/startup.svg)

| Seconds to the first token | First start | First start, graphs off | Later start | Later start, graphs off |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | **9.5** | **7.6** | **8.8** | **7.8** |
| vLLM | 168.1 | 121.6 | 45.2 | 31.1 |
| SGLang | 106.8 | 103.7 | 38.1 | 35.2 |

"First start" means that nothing is compiled yet, "later start" that the files compiled by an earlier start are still there. vLLM and SGLang support hundreds of models and compile much more than CrowdServe, which has one model and one kernel.

## Speed with a fixed number of clients

![Output tokens per second with 1, 8, 32, 64, 128 and 256 clients. CrowdServe 223, 1,202, 2,802, 3,891, 4,098 and 4,122. vLLM 306, 1,910, 4,545, 6,190, 7,080 and 6,122. SGLang 313, 1,836, 4,541, 6,597, 7,622 and 7,202. Hugging Face, up to 64: 56, 424, 1,496 and 2,689.](images/speed.svg)

Every client waits for its reply before it sends its next request. TTFT is the time to the first token, TPOT the time per output token after it. Prompts have 512 tokens and replies 128. Hugging Face has no server, so it gets the requests of all clients as one batch.

|  | Clients | 1 | 8 | 32 | 64 | 128 | 256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Output tokens per second | CrowdServe | 223 | 1,202 | 2,802 | 3,891 | 4,098 | 4,122 |
|  | vLLM | 306 | **1,910** | **4,545** | 6,190 | 7,080 | 6,122 |
|  | SGLang | **313** | 1,836 | 4,541 | **6,597** | **7,622** | **7,202** |
|  | Hugging Face | 56 | 424 | 1,496 | 2,689 |  |  |
| TTFT p50 (ms) | CrowdServe | 22 | 28 | **46** | **79** | 2,080 | 6,038 |
|  | vLLM | **16** | 23 | 51 | 110 | **238** | **346** |
|  | SGLang | 18 | **22** | 50 | 85 | 525 | 1,025 |
| TTFT p99 (ms) | CrowdServe | 25 | 48 | **82** | **130** | 2,175 | 6,153 |
|  | vLLM | 23 | **31** | 118 | 262 | **331** | **830** |
|  | SGLang | **20** | 40 | 109 | 246 | 967 | 1,928 |
| TPOT p50 (ms) | CrowdServe | 4.3 | 6.3 | 10.9 | 15.9 | 15.0 | **14.9** |
|  | vLLM | 3.2 | **3.9** | **6.5** | 9.3 | 16.3 | 40.7 |
|  | SGLang | **3.1** | 4.1 | **6.5** | **8.9** | **12.7** | 27.8 |
| TPOT p99 (ms) | CrowdServe | 4.5 | 6.8 | 11.5 | 16.9 | **16.0** | **15.7** |
|  | vLLM | 3.2 | **4.0** | **6.8** | 10.6 | 18.0 | 42.1 |
|  | SGLang | **3.1** | 4.3 | 6.9 | **9.4** | 16.2 | 35.2 |

Two of the bold numbers of CrowdServe need an explanation:

- **TTFT with 32 and 64 clients.** With 32 clients the repeats of the three engines overlap. With 64 the p99 is clearly lower. But clients only send a new request after a complete reply, so a slower engine also has fewer new prompts to deal with. With traffic that does not wait for the engine (next section), the TTFT of CrowdServe is the highest.
- **TPOT with 128 and 256 clients.** CrowdServe computes at most 64 requests at once by default. They run at a steady speed while the others wait, which is what the TTFT of 2 and 6 seconds shows.

The same with 32 clients and other prompts. In the last column all prompts begin with the same 1,024 tokens, followed by 64 of their own.

|  | 32 clients | 128 prompt tokens | 2,048 prompt tokens | Same start |
| --- | --- | ---: | ---: | ---: |
| Output tokens per second | CrowdServe | 2,946 | 1,341 | 2,649 |
|  | vLLM | **6,470** | 1,989 | **5,319** |
|  | SGLang | 5,821 | **2,293** | 5,255 |
| TTFT p50 (ms) | CrowdServe | 36 | **125** | 48 |
|  | vLLM | **20** | 220 | **28** |
|  | SGLang | 29 | 259 | 43 |
| TTFT p99 (ms) | CrowdServe | 55 | **188** | 55 |
|  | vLLM | **34** | 306 | **39** |
|  | SGLang | 54 | 632 | 72 |
| TPOT p50 (ms) | CrowdServe | 10.4 | 22.8 | 11.6 |
|  | vLLM | **4.5** | 14.5 | 5.6 |
|  | SGLang | 5.1 | **11.8** | **5.5** |

The low TTFT with 2,048 prompt tokens has the same explanation as above.

## Realistic traffic

Requests arrive at random moments, whether the engine is ready or not. The lengths of prompts and replies come from a real chat service (Azure, 2023): on average about 850 and 230 tokens. The limits are those of MLPerf for a small model, Llama 3.1 8B: the first token within 0.5 s, then at most 30 ms per token. Our model is 16 times smaller, so the limits are easy to meet at a low rate. The question is how far they hold.

|  | Highest rate with 99% of the requests within the limits | TTFT p50 at 12 per second (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CrowdServe | 12 per second | 46 | 134 | 14.3 | 19.7 |
| vLLM | 20 per second | 31 | 79 | **4.9** | **7.4** |
| SGLang | **24 per second** | **30** | **72** | 5.1 | 7.7 |

24 is the highest rate that was tested. In one of the 3 repeats CrowdServe reached only 10, and SGLang only 2, because it stopped once for 7 seconds.

## A crowd with the same questions

![Seconds until 256 clients have their complete replies, with 1, 20, 64, 128 and 256 different questions. CrowdServe with shared replies 1.0, 1.5, 2.2, 4.1 and 7.8. CrowdServe by default 5.3, 5.7, 6.3, 6.9 and 8.0. vLLM 1.7, 1.9, 2.3, 3.0 and 4.6. SGLang 3.1, 3.3, 3.5, 3.9 and 4.7.](images/crowd.svg)

256 clients send one request each at the same moment, with 512 prompt tokens and 128 output tokens. In the last column they arrive spread over one second. This is what shared replies are for.

|  | Different questions | 1 | 20 | 64 | 128 | 256 | 1, within 1 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All replies complete (s) | CrowdServe, `--shared-replies` | **1.03** | **1.47** | **2.22** | 4.08 | 7.84 | **1.61** |
|  | CrowdServe, default | 5.26 | 5.73 | 6.34 | 6.91 | 7.95 | 5.67 |
|  | vLLM | 1.71 | 1.85 | 2.26 | **2.96** | **4.62** | 2.17 |
|  | SGLang | 3.14 | 3.26 | 3.50 | 3.88 | 4.69 | 3.53 |
| TTFT p50 (ms) | CrowdServe, `--shared-replies` | 421 | 575 | **555** | 2,005 | 3,922 | 56 |
|  | CrowdServe, default | 2,669 | 2,975 | 3,422 | 3,771 | 3,972 | 2,336 |
|  | vLLM | **311** | **409** | 750 | 1,159 | 1,440 | 67 |
|  | SGLang | 365 | 704 | 899 | **1,119** | **1,195** | **35** |
| TTFT p99 (ms) | CrowdServe, `--shared-replies` | **464** | 643 | **824** | 2,771 | 6,571 | 168 |
|  | CrowdServe, default | 4,049 | 4,464 | 5,069 | 5,614 | 6,661 | 3,519 |
|  | vLLM | 515 | **630** | 1,033 | 1,733 | 3,457 | 136 |
|  | SGLang | 605 | 774 | 994 | **1,369** | **2,149** | **74** |

With shared replies and one question, CrowdServe is done 40% sooner than vLLM and 67% sooner than SGLang; with 20 questions, 20% and 55%. With 64 questions it is level with vLLM. With 128 and 256 it is behind both. Sharing is the whole reason for the good numbers: without it CrowdServe is the slowest in every column.

## Shared replies against a proxy

Equal requests can also be merged without touching the engine: a proxy in front of it sends them on once and copies the reply to everybody. [Ours](../benchmarks/merging_proxy.py) also serves clients that arrive while the reply is being written. It works with every engine, but it compares bytes, so requests with different length limits are different requests for it.

The crowd is the same as above, in a separate run with 3 repeats. "Own lengths" means that every client has its own limit, a random number from 64 to 191 tokens. All replies complete, in seconds:

| Different questions | 1 | 20 | 256 | 1, within 1 s | 1, own lengths | 20, own lengths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CrowdServe, `--shared-replies` | 1.09 | 1.55 | 7.88 | 1.67 | 1.28 | **1.89** |
| CrowdServe, default | 5.39 | 5.85 | 7.96 | 5.79 | 8.18 | 8.61 |
| CrowdServe behind the proxy | 0.62 | 1.13 | 7.89 | **1.19** | 3.58 | 8.18 |
| vLLM | 1.91 | 1.95 | **4.57** | 2.25 | 1.88 | 1.99 |
| vLLM behind the proxy | 0.45 | **0.74** | 4.66 | 1.26 | **1.20** | 2.01 |
| SGLang | 3.17 | 3.37 | 4.79 | 3.62 | 3.71 | 3.66 |
| SGLang behind the proxy | **0.44** | 0.76 | 4.92 | 1.23 | 1.39 | 3.52 |

By our rule from before the run, one side is faster only if the medians differ by at least 10% and the repeats do not overlap:

- **Exactly equal requests: the proxy wins**, in front of all three engines. With one question it is done 43% sooner than shared replies in front of CrowdServe itself, and 59% sooner in front of vLLM.
- **Own lengths: shared replies win on the same engine**, 2.8 times as fast with one question and 4.3 times with 20. The proxy can only merge requests that happen to have the same length too. Against vLLM behind the proxy they are level in both cases. With 20 questions they are also level with vLLM alone.

Why does the proxy win on the same engine? With one question it is ahead by 0.47 s, and 0.42 s of that have passed when the first token arrives (TTFT p50 56 ms against 472 ms). With shared replies the server still reads all 256 requests and turns each prompt into tokens, one after another, before the engine can see that they are equal. The proxy compares bytes and passes on one request.

So a proxy is the better choice if the requests are exactly equal, for example behind a button in a demo. Shared replies are worth it if the same question comes with different limits, and even then an engine that is faster in general can make up for them. The [full report](../benchmarks/results/2026-12-31-649b31e-suite.md) of this run has the ranges and the times to the first token.

## How often equal requests occur

The crowd above is made up. To see how often people really send equal requests, we counted them in [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY), public conversations with ChatGPT: 1,943,012 requests from 186,819 users in 387 days. A request is one message together with the whole conversation before it, because that is the prompt an engine sees.

| Equal to a request | All messages, from anybody | All messages, from another user | First messages, from anybody | First messages, from another user |
| --- | ---: | ---: | ---: | ---: |
| among the 10 before it | 2.43% | 0.15% | 7.15% | 0.53% |
| among the 100 before it | 3.91% | 0.45% | 10.14% | 1.66% |
| among the 1,000 before it | 5.01% | 1.27% | 12.40% | 3.57% |
| in the 10 seconds before it | 0.23% | 0.01% | 0.54% | 0.02% |
| at any time before it | 6.56% | 2.81% | 15.26% | 6.50% |

If about 100 requests are in progress at once, the second row says how many new ones could share a reply. In ordinary chats that is little. Most repeats come from the same user, who may well want a different reply. Shared replies are for the cases in which many people are led to the same question, and these conversations have no such case that we know of.

What this count cannot tell:

- The shares are upper limits. Only requests at temperature 0 can share a reply, and the count does not look at the temperature. It also treats all versions of the model as one.
- The rows with seconds belong to this service, which got one request in 17 seconds on average. A busier one has more equal requests in the same time. That is why the other rows count requests.
- A user is an IP address here. One person can have several, and several people can share one.

The [full table](../benchmarks/results/2026-12-31-equal-requests.md) has more rows.

## What each part brings

CrowdServe against itself, with one part switched off or on.

| Change | Clients | Output tokens per second | TTFT p50 | TPOT p50 |
| --- | --- | ---: | ---: | ---: |
| CUDA Graphs off | 1 | -66% | -2% | +202% |
| CUDA Graphs off | 32 | -36% | -1% | +58% |
| Prefix caching off | 32, same start | -21% | +83% | +23% |
| Shared replies on | 32, different prompts | -2% | +4% | +2.2% |

The last row is why shared replies are off by default. We had decided before the run that they stay on only if they make the TPOT at most 2% slower for users who have nothing to share. The measured 2.2% is less than the difference between two starts of the same server (up to 8%), so the real cost may well be smaller. We still follow the rule, because changing it after seeing the result would make our other rules worth less.

- **Reply caching** (`--reply-caching`) also keeps the reply for the next message of a conversation. It halves the prompt tokens that are computed in a chat of five turns, but the first token does not come sooner, so it is off by default too.
- **The router** with 2 copies of the engine: 75% of the prompt tokens come from the cache, against 62% if requests are only spread evenly. The TTFT p50 is 36 ms against 39 ms, but the runs overlap.

## A long run

15 minutes of realistic traffic at 5 requests per second, and one client in ten leaves before its reply is complete. Of 4,605 requests none failed. Afterwards no request and no block of the cache was left behind. The TTFT p99 was 101 ms in the first 5 minutes and 110 ms in the last 5.

## Speed without a server

All prompts are submitted at once, again with 512 prompt tokens and 128 output tokens each. Medians over 5 runs.

| Output tokens per second | 1 prompt | 8 prompts | 32 prompts | 64 prompts |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | 240 | 1,484 | 3,537 | 4,772 |
| nano-vllm | **285** | **1,890** | **4,980** | **6,975** |
| Hugging Face `generate()` | 52 | 403 | 1,514 | 2,532 |

## Size and energy

|  | Installed (GB) | Without CUDA and PyTorch (GB) | Python packages | Lines of its own code |
| --- | ---: | ---: | ---: | ---: |
| CrowdServe | **6.1** | **0.39** | 67 | 4,800 |
| vLLM | 9.8 | 3.20 | 199 | 1,498,809 |
| SGLang | 10.2 | 3.46 | 206 | 1,851,877 |
| nano-vllm | 8.1 | 1.39 | **59** | **1,197** |

With 64 clients the GPU uses 38 joules for 1,000 output tokens, against 24 with vLLM, 22 with SGLang and 48 with Hugging Face. The power is nearly the same for the three servers, so the difference is the speed.

## Where CrowdServe is slower, and why

- **Tokens per second and TPOT, few clients.** With one client a decode step takes about 4 ms, and the [profile](../benchmarks/results/2026-12-30-19cd9c1-decode-step.md) shows the GPU busy for 96% of it. A whole token takes vLLM and SGLang 3.1 to 3.2 ms, so the model itself runs slower on the GPU in CrowdServe. Our guess at the reason: CrowdServe multiplies by separate matrices for queries, keys and values, and for the two halves of the MLP. The other three engines join them, which gives fewer and larger GPU operations.
- **Tokens per second and TPOT, many clients.** The same profile shows two more costs. With 32 and 64 clients, 14% and 20% of a decode step is CPU work during which the GPU waits, mostly turning tokens into text. vLLM and SGLang prepare the next step while the GPU is still busy. Running requests also wait whenever new prompts are computed in the same step: with 32 clients a step without prompts takes 6.5 ms, while TPOT is 10.9 ms.
- **Short prompts, and prompts with the same start.** Here CrowdServe reaches only about half of the tokens per second of the others. With 128 prompt tokens, 1 token in 20 comes after a gap of 24 ms or more, against 6.5 ms with vLLM. A guess: CrowdServe uses CUDA Graphs only for decoding, so even a short prompt pays the full price of launching the model. Without graphs a step for a single token takes 13 ms instead of 4.3 ms.
- **TTFT with 1 and 8 clients, and with realistic traffic.** The same guess: vLLM and SGLang use graphs for prompts too.
- **Highest rate of realistic traffic.** This follows from the tokens per second. At 14 requests per second new requests arrive faster than CrowdServe completes them, and a queue grows.
- **TTFT with 128 and 256 clients, and a crowd with many questions.** CrowdServe runs at most 64 requests at once by default, vLLM up to 256 on this GPU. With `--max-num-seqs 256` and 256 clients the TTFT p99 falls from 6.2 s to 0.3 s and the tokens per second rise by 12%, to 4,608, but the TPOT p50 rises from 15 to 54 ms. The limit is not why CrowdServe generates fewer tokens: vLLM with a limit of 64 still reaches 6,370 per second.
- **TTFT p50 when a crowd arrives.** The server turns prompts into tokens one after another, on the same thread that sends the replies. That takes about 1.3 ms for a prompt of 512 tokens (measured on another CPU, with a similar tokenizer), so about a third of a second for 256 of them. With this delay a test without a GPU gives a TTFT close to the one in the table. For the TTFT of the crowd that arrives within 1 s, the same thread is our guess.
- **nano-vllm is faster in process.** It also joins the matrices described above, and it turns tokens into text once at the end. CrowdServe does that for every token, which is 21% of a decode step with 64 requests.
- **nano-vllm is smaller in code and packages.** It has no HTTP server, no router and no C++ part.

All result files with settings and versions are in [`benchmarks/results/`](../benchmarks/results/). The ones shown here begin with `2026-12-30-19cd9c1`.

## Repeat the measurements

To repeat all measurements on [Modal](https://modal.com) (it needs an account and `pip install modal`; the full run cost 13.49 dollars, and the part with the proxy, which was added later, 1.96):

```bash
python benchmarks/suite_plan.py
python scripts/gpu_suite_modal.py --quick
python scripts/gpu_suite_modal.py
python scripts/gpu_suite_modal.py --status
python scripts/gpu_suite_modal.py --download
```

The first command prints the plan and the expected cost, the second is a short trial, and the third starts the full run, which goes on without your computer. To count the equal requests again, which needs no GPU: `python -m modal run scripts/count_repeats_modal.py`. To draw the charts again:

```bash
pip install -e ".[bench]"
python benchmarks/plot_comparison.py <JSON files of suite, comparison-startup-kept and comparison-startup-deleted>
```
