# Design decisions

The choices that shaped CrowdServe, what else we considered, and what we would like to change. The numbers are from an NVIDIA A10. [`BENCHMARKS.md`](BENCHMARKS.md) has the final comparison with other engines.

## C++ for the runtime, Python for the model

The scheduler and the cache manager are C++, the model is PyTorch. The model spends its time in GPU operations, so rewriting it in C++ would gain little and would mean rebuilding a tensor library. The bookkeeping is pure integer work with strict ownership rules, which suits C++ and its sanitizers.

C++ is not what makes CrowdServe fast. Against our Python version of the same classes it is 7 times as fast at allocating blocks and 42 times at finding a prefix, but both take so little time that the whole step does not get measurably shorter: scheduling and bookkeeping are less than 0.1 ms of a step of 4 to 9 ms.

## Hash chains, not a radix tree

SGLang finds shared prefixes with a radix tree, vLLM with hashes of blocks. We chose hashes: a dictionary and a list are easier to test than a tree that splits and merges its nodes. The price is that only complete blocks of 16 tokens are shared, so up to 15 tokens at the end are computed again.

We check the tokens after every match. A 64-bit collision is very unlikely, but it would send one user's context to another user, and the check costs almost nothing.

## Plain LRU for eviction

We looked at policies that weigh how often or how recently a block was used. They are not needed: a request holds its whole chain of blocks and releases it from the end, so plain LRU already evicts the ends of chains first.

## Preemption by computing again

When memory runs out, a request can be moved to the CPU or thrown away and computed again. We compute again. It needs no second memory manager, and the prefix cache often still has most of the request.

## One owner thread

The first plan had a queue with locks in C++. Now one Python thread owns the runtime, and requests reach it through a normal Python queue. The C++ code has no locks and no race conditions, and we have not measured a reason to change that.

## Measure, change one thing, measure again

Before optimizing, we profiled a decode step: at 8 requests, about three quarters of the time went into launching GPU operations, not into computing. We fixed a rule beforehand: a change stays only if the time per token with 32 clients falls by at least 5% and nothing else gets more than 5% worse. Every comparison ran the old and the new version on the same machine.

| Change | Time per output token with 1, 8, 32 and 64 clients |
| --- | --- |
| RMSNorm as one GPU operation | -16%, -14%, -13%, -11% |
| Position encoding once per step, not once per layer | -19%, -19%, -14%, -10% |
| Sampling all greedy requests together | +2%, -1%, -8%, -14% |
| CUDA Graphs for the decode step | -71%, -66%, -46%, -30% |
| Attention for several prompts at once | 0%, +1%, -10%, -14% (time to the first token -15%, -36%, -28%, -30%) |

The result files are in [`benchmarks/results/`](../benchmarks/results/).

## Shared replies

Prefix caching saves the work for equal prompts, but every request still generates its own reply, even if all replies are the same. At temperature 0 they are, so the engine can compute one and send it to everybody.

The idea of answering equal requests together is not new. HTTP caches call it request coalescing, and gateways in front of language models do it too. We do it inside the engine, where a late request can join at any token, has its own length limit and stop strings, and nothing changes for the scheduler. A related idea is in [SpecScale](https://arxiv.org/abs/2609.39334), which computes the common tokens of several candidates of one search only once.

### When a proxy is the better choice

A proxy in front of the engine can merge equal requests too, and works with every engine. We built one and [measured both](BENCHMARKS.md#shared-replies-against-a-proxy). If all requests are exactly equal, the proxy is faster, even in front of CrowdServe. If every user has a different length limit, it can hardly merge anything, and shared replies are 2.8 to 4.3 times as fast on the same engine.

We keep shared replies for that second case, and do not claim that they are the best way in the first one.

### Shared replies are off by default

Before the final benchmark we decided that sharing stays on by default only if it makes the time per token at most 2% slower for users who have nothing to share. The result was 2.2%. That is less than the difference between two starts of the same server, so the real cost may be smaller. We follow the rule anyway: a rule that is changed after seeing the result is not a rule.

## The model decides the default temperature

The OpenAI API uses temperature 1 when a request does not set one. A model this small then picks an unlikely token now and then, and the rest of the reply follows it into nonsense. So the server takes the defaults for `temperature`, `top_p` and `top_k` from the `generation_config.json` that comes with the model. The file also recommends a repetition penalty of 1.1, which the engine does not support. The benchmarks always set temperature 0 and are not affected.

## Reply caching is off by default

`--reply-caching` halves the prompt tokens that are computed in a chat of five turns. The first token still does not come sooner, because computing a few hundred tokens takes only milliseconds with a model this small. We expect a benefit with larger models, but have not measured it.

## The router matches text, not tokens

The router could compute the same hashes as the engine and know exactly which blocks match. Then it would need the tokenizer, the chat template and the hash seed, always in the same version as the engine. Comparing text needs none of this. In our benchmarks the router never sent a request to a server that had already evicted the text.

## The demo runs on two clouds

The engines run on Modal, because a GPU there is paid per second and costs nothing while it sleeps. This suits an engine that starts in about 9 seconds. The router needs no GPU, but it keeps its trees in memory and holds streams open, so it runs on one small AWS server that is always the same machine while the demo is on. AWS Lambda would not work: several copies of the function would not know which engine has which conversation.

Caddy, a small web server, does HTTPS and checks the API key, so CrowdServe itself has no code for either.

## What we would change next

1. **Join the weight matrices** for queries, keys and values, and those of the MLP. The other engines do, and it is our best guess why a step with one request is slower here.
2. **Prepare the next step while the GPU is busy.** With 64 clients the GPU waits for the CPU during 20% of a decode step.
3. **Split long prompts into parts**, so that one long prompt does not delay everybody else's next token.
4. **CUDA Graphs for prompts**, for a faster first token with short prompts.
