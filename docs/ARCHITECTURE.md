# Architecture

CrowdServe has three layers, and one rule separates the first two: **C++ owns the bookkeeping, Python owns the tensors.**

| Layer | Language | What it does |
|---|---|---|
| Runtime (`csrc/`) | C++20 | Decides which requests run in each step, and which KV cache block belongs to whom |
| Engine and model (`crowdserve/`) | Python, PyTorch, Triton | Runs the model on the GPU, samples tokens, turns them into text |
| Server and router (`crowdserve/server.py`, `crowdserve/router/`) | Python, FastAPI | HTTP, streaming, several copies of the engine |

The runtime sees only integers: token ids, block ids, reference counts and hashes. It never touches a tensor and does not link against PyTorch. Python reaches it as the module `crowdserve._runtime`, built with pybind11.

## One step

The engine repeats this until no request is left:

```
new requests ──> queue
                   │
                   v
   C++  schedule()   choose the requests of this step,
                     look up cached prefixes, hand out blocks
                   │  flat arrays: tokens, positions, block tables, slots
                   v
   GPU  forward      write new keys and values into the cache,
                     attend through the block tables
                   │  one row of logits per request
                   v
   Python            sample one token per request, decode the text,
                     check stop strings and length
                   │
                   v
   C++  update()     store the tokens, register finished blocks
                     for reuse, free the blocks of finished requests
                   │
                   v
              text to the clients
```

A step can mix requests that generate their next token (decode) with new prompts (prefill). Every request in a step gets exactly one new token.

One thread owns the engine and is the only one that calls into C++. The web server runs in another thread. New requests go through a queue, results come back through `asyncio`. So the C++ code needs no locks.

## The KV cache

While a model generates text, it needs the keys and values of all earlier tokens. The cache is one block of GPU memory, allocated at the start and cut into blocks of 16 tokens. Each request has a **block table**: the list of its blocks, in order, wherever they are in memory. A request takes a new block only when its last one is full.

| Class | Job |
|---|---|
| `BlockPool` | Reference count and generation of every block |
| `BlockAllocator` | The list of free blocks. Hands out all blocks that were asked for, or none |
| `PrefixCache` | Finds blocks by the hash of their content |
| `CacheEvictor` | Unused but still valid blocks, least recently used first |
| `KVCacheManager` | The block tables of all requests; uses the four classes above |
| `Scheduler` | Queues, admission, preemption |

A block is always in one of three states: *free*, *active* (some request uses it) or *cached* (nobody uses it, but its content can be reused). The tests check after every operation that the three add up to the size of the pool.

### Prefix caching

Two prompts that start with the same text have the same keys and values for that part, so it only has to be computed once.

1. A prompt is cut into blocks of 16 tokens. The hash of a block covers its tokens **and the hash of the block before it**, so two blocks match only if everything before them matches too.
2. The first hash covers the model, its revision, the number format and the block size. Values of another setup can never match.
3. A new request follows the chain of hashes until the first block that is not in the cache. It adds a reference to the blocks it found and allocates blocks for the rest.
4. A match by hash is not trusted. The tokens of the block and its link to its parent are compared as well. The link contains the parent's generation, a counter that grows whenever a block is handed out again, so a link to a reused block no longer fits.
5. A block is registered after its values have been written, and is never changed again.

When a request ends, its blocks are released from last to first. The evictor therefore always takes the end of a chain before its beginning, and no block in the cache ever loses its parent.

By default only prompts are registered. With `--reply-caching` replies are too, which helps when the next message of a conversation repeats the reply.

## The scheduler

In each step:

1. Every running request gets room for one more token. If there is no free or cached block left, the request that was admitted last is **preempted**: it gives back its blocks and goes to the front of the waiting line. Later it is computed again, usually with help from the prefix cache.
2. If nobody had to be preempted, waiting requests are admitted in the order of their arrival. Admission stops at the first one that does not fit into the token budget (4,096 per step), the limit of running requests (64) or the free blocks.

Cached prefix tokens do not count against the budget. A request that could never fit is refused at once.

## The GPU side

**Decode steps** use the Triton kernel in `crowdserve/kernels/paged_attention.py`. It reads keys and values directly from the blocks. Without CUDA or Triton, a plain PyTorch version takes over, which is also the reference in the tests.

At startup the engine records the whole decode step as **CUDA Graphs**, for batches of 1, 2, 4, 8 and then every multiple of 8. A step copies its inputs into fixed buffers and starts the recorded graph with the next larger size. The unused rows are padding, which points to an extra block that no request ever gets. This removes the time that Python and PyTorch need to launch hundreds of GPU operations one by one.

**Prompts** run without graphs. Prompts of similar length are padded into groups, and each group is one attention call.

## Shared replies

With `--shared-replies`, the engine distinguishes requests from *computations*. A computation has a prompt, the tokens generated so far, and any number of members. The runtime only knows computations, so a crowd with one question takes one row of the batch and one set of blocks.

A new request joins a running computation if:

- both have the same prompt tokens and temperature 0,
- it has no stop strings, or the computation has not produced a token yet, and
- its length limit fits, or the limit of the computation can be raised.

Otherwise it starts its own. A request that joins late gets everything it missed with its first piece of text. Every member ends at its own limit, stop string or stop token, and can leave at any time. The computation ends with its last member.

Requests with a temperature above 0 are never shared, because their answers are supposed to differ.

## The router

`crowdserve/router/` is a separate process in front of several servers. For every server it keeps a radix tree of the prompts it has sent there. A new request goes to the server that already has at least half of its text, otherwise to the one with the least work. If one server has much more work than another (more than 8 requests and more than 1.5 times as many), the least busy one is chosen in any case.

The router cannot see what a server has evicted, so it may guess wrong. That costs time but never gives a wrong answer, because the engine checks every block itself.

It asks every server for its health every 2 seconds. If a server fails before the first piece of a reply, the request is sent to another one. After that the client gets an error, because part of the text is already out.

## How it is tested

- The C++ classes have unit tests that run under AddressSanitizer and UndefinedBehaviorSanitizer.
- The cache also exists in Python (`crowdserve/reference/`), only for tests. Random sequences of operations must give the same result in both.
- The model is compared with Hugging Face, and every optimization with the plain version: caching on and off, one request alone and in a batch, with and without preemption, graphs and no graphs, sharing on and off. On a small random model in 32-bit precision the tokens must be identical.
- On the GPU in `bfloat16` identical tokens are not possible, because the order of additions changes tiny rounding differences. There the error against 32-bit precision must not be clearly larger than that of the PyTorch reference.
