# CrowdServe

An LLM inference engine for Qwen2.5-0.5B-Instruct. When many users ask the same question at the same moment, CrowdServe computes the answer once and streams it to all of them, including the users who arrive while it is still being written.

The scheduler and the KV cache manager are C++20, the model and the server are Python and PyTorch, and the decode step runs our own Triton attention kernel inside CUDA Graphs. It serves an OpenAI-compatible API with streaming. Two people built it to learn how engines like vLLM work, so it is small: about 4,800 lines without the tests.

![Seconds until 256 clients have their complete replies, with 1, 20, 64, 128 and 256 different questions. CrowdServe with shared replies 1.0, 1.5, 2.2, 4.1 and 7.8. CrowdServe by default 5.3, 5.7, 6.3, 6.9 and 8.0. vLLM 1.7, 1.9, 2.3, 3.0 and 4.6. SGLang 3.1, 3.3, 3.5, 3.9 and 4.7.](docs/images/crowd.svg)

## Results in short

One NVIDIA A10 per engine, the same model and prompts, 85% of the GPU memory, and everything else at each engine's default. We compared vLLM 0.36.0, SGLang 1.0.1, nano-vllm and Hugging Face `generate()`.

| | CrowdServe | vLLM | SGLang | Hugging Face |
| --- | ---: | ---: | ---: | ---: |
| 256 clients, 1 question: all replies complete (s) | **1.0** with `--shared-replies`, 5.3 without | 1.7 | 3.1 | |
| 256 clients, 256 questions: all replies complete (s) | 7.8 with `--shared-replies`, 8.0 without | **4.6** | 4.7 | |
| First start of the server to the first token (s) | **9.5** | 168.1 | 106.8 | |
| Output tokens per second, 1 client | 223 | 306 | **313** | 56 |
| Output tokens per second, 64 clients | 3,891 | 6,190 | **6,597** | 2,689 |
| Highest rate of realistic traffic within the MLPerf limits (requests per second) | 12 | 20 | **24** | |
| GSM8K, right answers of 1,319 | 656 | 651 | 635 | 651 |

CrowdServe is first when a crowd repeats its questions and when a server starts. It is behind vLLM and SGLang in general speed, at 46% to 73% of their tokens per second. The differences on GSM8K are within what chance explains.

[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) has every number, including all the ones we lose, and explains where CrowdServe is slower and why.

## What is in it

- **Shared replies** (`--shared-replies`). Requests with the same prompt at temperature 0 use one row of the batch, also when they arrive late. Each user keeps their own length limit and stop strings. We found nothing like it in the source of vLLM 0.36.0 and SGLang 1.0.1. It is [off by default](docs/DECISIONS.md#shared-replies-are-off-by-default).
- **Paged KV cache** in C++: blocks of 16 tokens, reference counting, eviction of the least recently used block.
- **Prefix caching.** Requests that start with the same text share its blocks. Lookup goes through chained hashes, and the tokens are compared too, so a hash collision cannot mix up two prompts.
- **Continuous batching** in C++. New requests join at every step. When memory runs out, the newest request is paused and computed again later.
- **Triton kernel and CUDA Graphs** for the decode step.
- **Router** for several copies of the engine. It sends a conversation to the copy that already has it in its cache, and to another one if that copy fails.

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) explains how the parts work together, and [`docs/DECISIONS.md`](docs/DECISIONS.md) why they are built this way.

## Run it

You need Python 3.11 or newer, a C++20 compiler and an NVIDIA GPU.

```bash
git clone https://github.com/Vineeth-Varanasi/crowdserve
cd crowdserve
python -m venv .venv && source .venv/bin/activate
pip install -e ".[cuda]"
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct
python -m crowdserve.server --model models/Qwen2.5-0.5B-Instruct --shared-replies
```

Without a GPU, install with `pip install -e .` and add `--device cpu --num-blocks 256` to the last command. It is slow, but everything except the Triton kernel and CUDA Graphs works.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is a KV cache?"}], "max_tokens": 100}'
```

Any OpenAI client works with `http://127.0.0.1:8000/v1` as its base URL. `/stats` shows what the cache and the queue are doing.

For several copies of the engine, start one server per copy and the router in front of them:

```bash
python -m crowdserve.router --replicas http://127.0.0.1:8000,http://127.0.0.1:8001
```

[`deploy/README.md`](deploy/README.md) is a guide to a public demo with HTTPS: two engines on Modal and the router on a small AWS server.

## Limits

- One model family (Qwen2.5), and one GPU per engine. All results are from one model on one type of GPU.
- Long prompts are not split into parts. When half of the prompts have 2,048 tokens, 1 of 100 tokens comes after a gap of 74 ms or more, against 8 ms for a typical one.
- A shared reply needs the same prompt, temperature 0, and users who ask while the reply is still being written. Different prompts gain nothing from it. We do not know how often real users do this.
- The server has no login and no rate limit. Put something in front of it before you open it to the internet, as the deployment guide does.

## License

[Apache 2.0](LICENSE)
