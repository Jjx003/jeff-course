# Memory arithmetic speed drill

Optimization engineers do quick memory estimates constantly. Before a benchmark runs, before a GPU is rented, before a serving limit is promised to a customer, someone usually asks a version of:

- Will the weights fit?
- How much KV cache does this context length consume?
- How many LoRA adapters can sit beside the base model?
- How much work is wasted because this batch is padded?

This drill turns those questions into quick numeric practice. The answers are nearest whole numbers. You are not trying to derive a perfect hardware model; you are building enough taste to catch impossible plans before they waste an afternoon.

## What you will practice

The generated prompts cover eleven common estimates:

| Quantity | Formula | Why it matters |
|---|---|---|
| BF16 weight memory | parameters x 2 bytes | Baseline size for unquantized inference |
| Raw INT4 weight memory | parameters x 0.5 bytes | Rough lower bound for weight-only quantized inference |
| Groupwise INT4 with scales | parameters x $(4 + 16/G)$ / 8 bytes | What a real INT4 checkpoint costs once its FP16 scales are counted |
| Full fine-tuning memory | parameters x 16 bytes | Why freezing the base (LoRA) is the first big saving |
| LoRA adapter parameters | $r(d_\text{in} + d_\text{out})$ | Cheap task-specific storage compared with a dense matrix |
| KV cache per token | layers x KV heads x head dim x 2 x bytes | The slope that long contexts multiply |
| KV cache per request | per-token bytes x tokens | Main limiter for long-context concurrent serving |
| Paged KV blocks | $\lceil T/B \rceil$ | How a paged cache allocates, and what the last block wastes |
| Decode time floor | weight bytes / bandwidth | The memory-bound floor on batch-1 latency |
| Ridge point | peak FLOP/s / bandwidth | The arithmetic intensity a kernel needs to stop being memory-bound |
| Padding waste | (padded - real) / padded | Hidden throughput loss in naive batching |

Every generated item can be answered from one short formula, and every explanation shows the numbers worked through, so a miss tells you which step went wrong. Times and ridge points accept 3% slack, because the useful skill is the order of magnitude and the first digit, not the fourth.

## How to work

Do the arithmetic directly. Keep a scratchpad if you want, but resist reaching for a calculator on every question. The useful skill is the ability to look at a shape and say, "That is about 4 GB," or, "This batch is wasting roughly a third of its token slots."

For example, a 7B-parameter model in BF16 is approximately:

$$
7 \times 2 = 14\ \text{GB}
$$

That estimate ignores small overheads such as metadata, embedding padding, allocator fragmentation, and runtime workspace. It is still the right first number to carry in your head.

## Why the drill comes here

The previous lab showed that a low-rank adapter can be counted with:

$$
r(d_\text{in}+d_\text{out})
$$

The next modules move into attention kernels and serving systems, where the same habit becomes even more valuable. FlashAttention is motivated by avoiding $L^2$ materialization. KV-cache serving is constrained by the cache size, which is a product of six
counts — layers, KV heads, head dimension, a 2 for keys and values, cached
tokens, and bytes per value:

$$
L_\text{layers} \times H_\text{kv} \times D_\text{head} \times 2 \times T \times B_\text{dtype}
$$

Continuous batching improves utilization only if memory and token slots are available. So this drill is a bridge: from one adapter matrix to the arithmetic behind a whole inference server.

## Recap

Approximate memory math is not a replacement for profiling. It is the filter that tells you which profiles are worth running. Aim for fast, explainable answers; the system-specific corrections can come later.
