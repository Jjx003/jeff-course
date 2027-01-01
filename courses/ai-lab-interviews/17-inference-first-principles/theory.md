# The KV Cache

## What it is

To generate the next token, attention compares the newest token's query with the keys of every token so far, then mixes their values. Earlier tokens' keys and values never change, because causal attention means they cannot see later tokens. So store them: that is the KV cache.

Suppose you already have 1,000 tokens and generate one more.

- **Without a cache:** rerun all 1,000 tokens, about $1000^2/2 = 500{,}000$ query-key comparisons per head.
- **With a cache:** run one token, 1,000 comparisons.

Summed over $n$ generated tokens, attention work grows as $O(n^3)$ without a cache and $O(n^2)$ with one.

## What it costs

$$\text{bytes} = \underbrace{2}_{K,V} \cdot L \cdot G \cdot d_h \cdot \underbrace{w}_{\text{bytes per number}} \cdot S \cdot b$$

- $L$: layers
- $G$: KV heads per layer (fewer than the query heads under GQA)
- $d_h$: numbers per head
- $S$: tokens per sequence
- $b$: sequences in the batch

> **Worked example (Llama-2-70B):** $L = 80$, $G = 8$, $d_h = 128$, and bf16 gives $w = 2$.
>
> Per token: $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes, about 0.33 MB.
>
> Per 32k sequence: $0.328 \text{ MB} \times 32{,}768 \approx 10.7$ GB. For 32 of them: $10.7 \times 32 \approx 344$ GB.

| Context | Per sequence | Batch 32 |
|---|---|---|
| 4k | 1.3 GB | 43 GB |
| 32k | 11 GB | 344 GB |
| 128k | 43 GB | 1.4 TB |

**Key idea:** The weights are 140 GB. At 32k context and batch 32 the cache is more than twice the model. After the weights, cache memory usually decides how many users you can serve at once.

![Two panels showing KV cache size against context length and against batch size for MHA, GQA and MQA, against an HBM headroom line.](/courses/ai-lab-interviews/kv-cache-growth.svg)

The cache costs bandwidth too, because every decode step reads all of it. "Intensity equals batch size" counts only weight reads. For this model at batch 32, each step does $2 \times 70\times10^9 \times 32 = 4.48$ TFLOPs and reads:

| Context | Weights + cache | FLOP/byte |
|---|---|---|
| cache ignored | 140 GB | 32 |
| 4k | 140 + 43 = 183 GB | 24 |
| 32k | 140 + 344 = 484 GB | 9 |

Batching shares the weight read, but each sequence has its own cache. So long context makes decode *more* memory-bound, and larger batches help less.

## What to do about it

- **GQA** — fewer KV heads, usually 4–8x less cache with little quality loss.
- **KV quantization** — store K and V in int8 or int4 rather than 16 bits, for 2–4x less. The cache is created while serving, so the method must be fast. Keys often have more extreme outliers than values.
- **Paged attention** — stop reserving space you never use; see below.
- **Eviction or sliding window** — drop old tokens. Cheap, but it loses information. It also fails badly if you drop the very first tokens, because models learn to park spare attention there ("attention sinks"). Streaming schemes keep those permanently.
- **Prefix sharing** — store a common system prompt once. With 64 requests sharing 2,000 tokens, you avoid $63 \times 2000 = 126{,}000$ token entries, about 41 GB for the model above. You also skip recomputing the prefix. Agents that resend a growing conversation every turn benefit greatly. vLLM's prefix caching and SGLang's RadixAttention do this automatically.
- **MLA (multi-head latent attention)** — DeepSeek's design. Cache one small compressed vector per token and expand it when needed. It reduces the cache by more than an order of magnitude compared with one KV pair per query head.

# Batching

## Why static batching fails

Static batching runs a group of requests until *all* have finished. Take 32 requests: one wants 2,000 tokens, the other 31 want 50 each.

- Slots occupied: $32 \times 2000 = 64{,}000$
- Useful tokens: $2000 + 31 \times 50 = 3{,}550$
- Useful share: $3550/64000 \approx 5.5\%$

After step 50, 31 slots sit empty while the server keeps rereading the weights for one sequence.

## Continuous batching

Make scheduling decisions after every decode step instead of every batch. When a sequence emits its end-of-sequence token (EOS), remove it and give the slot to a waiting request on the next step.

**Key idea:** Each weight read should serve as many sequences as possible, so never leave slots idle. In the example, perfect refilling would give up to $64000/3550 \approx 18$x more tokens in the same time. Published gains of 10–20x over naive static batching depend on output lengths varying this much; with uniform lengths the gain is small.

## Chunked prefill

A long prompt can block everyone else. Prefilling 8,000 tokens into a 7B model takes $2 \times 7\times10^9 \times 8000 = 112$ TFLOPs. At an achieved 400 TFLOP/s that is 280 ms, during which every active user's text freezes.

Chunked prefill cuts the prompt into pieces, say 512 tokens (18 ms each), and runs decode steps between or alongside them. The new request's first token arrives slightly later; everyone else's output stays smooth.

## Disaggregated prefill and decode

Go further and run the two phases on separate groups of GPUs. Prefill needs compute and decode needs bandwidth, so each pool can be sized and tuned for its own job.

![Two timelines. The top shows a single colocated GPU where a 120 ms prefill blocks a regular cadence of 12 ms decode steps, leaving a 132 ms gap with no tokens. The bottom shows a separate prefill pool and decode pool, where the decode cadence is uninterrupted.](/courses/ai-lab-interviews/prefill-decode-disaggregation.svg)

There are two costs. The finished cache must be sent across: for the 70B model, an 8,000-token prompt makes 2.6 GB, or about 52 ms over a 50 GB/s link, partly hidden by sending layers as they finish. And the pools must be sized to match the traffic's ratio of prompt to output tokens, which changes over time.

"When would you disaggregate?" Answer: at large scale, when TTFT *and* TPOT targets are both strict and long prompts mix with active generations. At small scale, chunked prefill is simpler. Kimi's Mooncake was a prominent early public system; vLLM and SGLang now support the approach.

## Paged attention

**Gotcha:** Paged attention fixes **wasted memory**, not the size of each cache entry.

The simple design reserves one contiguous buffer per request, sized for the longest possible output. Reserve 4,096 tokens, stop after 100, and $3996/4096 \approx 98\%$ is wasted. That is *internal* fragmentation: unused space inside a reservation. As buffers of different sizes come and go, the free gaps between them may also be too small to use, which is *external* fragmentation.

Paged attention borrows virtual memory from operating systems. The cache is split into small fixed-size blocks, 16 tokens each in vLLM's original design. A per-sequence **block table** records where each block lives, so blocks need not be adjacent. Those 100 tokens need $\lceil 100/16 \rceil = 7$ blocks, or 112 slots, wasting only 12.

Consequences:

- Less waste means more sequences fit, so throughput rises.
- **Sharing is easy.** Two sequences with the same prompt can point at the same blocks. When one needs to change a shared block it gets its own copy first ("copy-on-write").

# Sampling

The model outputs one score, or **logit**, per vocabulary token. Softmax turns these into probabilities. Sampling methods decide which tokens may be picked and how often.

![Three panels showing one next-token distribution under temperature, top-k, and top-p, on a log scale.](/courses/ai-lab-interviews/sampling-strategies.svg)

Use probabilities 0.60, 0.20, 0.12, 0.05, 0.03 as a running example.

**Greedy** — always take the most likely token. Repeatable, but open-ended text often falls into loops.

**Temperature** — divide the logits by $T$ before softmax. $T<1$ makes the favourite more dominant, $T>1$ evens things out, and $T\to0$ approaches greedy. No token is removed.

**Top-k** — keep the $k$ most likely tokens and renormalize, meaning rescale so they sum to 1. With $k=2$: $0.60/0.80 = 0.75$ and $0.20/0.80 = 0.25$. The weakness is that $k$ is fixed. It admits poor tokens when the model is confident and cuts good ones when many are plausible.

**Top-p (nucleus)** — keep the smallest set whose total probability reaches $p$. With $p = 0.9$, the running totals are 0.60, 0.80, 0.92, so three tokens stay, and after renormalizing they have 0.65, 0.22, 0.13. The number kept adapts to the distribution.

**Min-p** — keep tokens with probability at least $p \times p_{\max}$, where $p_{\max}$ is the top token's probability. With $p = 0.1$ the cutoff is $0.1 \times 0.60 = 0.06$, which keeps three. It is often more robust at high temperature, where top-p can admit a long tail of unlikely tokens.

**Repetition and frequency penalties** — lower the logits of tokens already used. Frequency penalties subtract an amount proportional to the count; the common repetition penalty rescales the logit instead. Both are blunt and can damage legitimate repetition such as indentation or a person's name.

![A vertical pipeline from next-token logits to a sampled token id: apply repetition and frequency penalties on the logits, divide by temperature T, truncate with top-k, top-p or min-p by setting the rest to minus infinity, renormalise with a softmax over the survivors, then sample. A note gives an example: top-p at 0.9 over probabilities 0.60, 0.20, 0.12, 0.05, 0.03 keeps three tokens.](/courses/ai-lab-interviews/sampling-pipeline.svg)

**Pitfall:** Order matters. The usual order is penalties, temperature, truncation, renormalize, sample. Temperature changes the probabilities, so top-p must measure them afterwards.

# Speculative Decoding

Decode is slow because each token needs another full read of the weights. Speculative decoding tries to get several tokens per read:

1. A small **draft model** quickly proposes $\gamma$ tokens.
2. The large **target model** runs once over them all and returns its own probabilities at every position.
3. Keep proposals from left to right until one is rejected.

## Why the output distribution is exact

For a proposed token $x$, accept with probability $\min(1, p_{target}(x)/p_{draft}(x))$. On rejection, sample a replacement from what the draft under-supplied: $\max(0, p_{target} - p_{draft})$, renormalized.

> **Worked example (two tokens):** The target wants A 60%, B 40%. The draft proposes A 80%, B 20%.
>
> - A is proposed too often. Accept it with probability $0.6/0.8 = 0.75$, giving $0.8 \times 0.75 = 0.60$ accepted A.
> - B is always accepted, since $0.4/0.2 > 1$. That gives 0.20.
> - The remaining $0.8 \times 0.25 = 0.20$ are rejections. Residual: $\max(0, -0.2) = 0$ for A and $0.2$ for B, so the replacement is always B.
>
> Totals: A 0.60, B $0.20 + 0.20 = 0.40$. Exactly the target.

**Key idea:** A bad draft model makes this slower, never worse in quality. Quantization and cache eviction change the model's outputs; speculative decoding does not change the distribution (apart from floating-point effects).

**Intuition (why it is fast):** Checking 5 positions reads the weights once, just like generating 1 token. The extra arithmetic uses compute that was idle. When large batches already keep the compute busy, the benefit shrinks or disappears.

## How much it helps

Let $\alpha$ be the chance that each draft token is accepted, assumed equal and independent. Every step yields at least one token from the target. A second needs one acceptance, a third needs two, and so on:

$$\mathbb{E}[\text{tokens per step}] = 1 + \alpha + \alpha^2 + \dots + \alpha^{\gamma} = \frac{1-\alpha^{\gamma+1}}{1-\alpha}$$

This counts the one token the target supplies: the replacement after a rejection, or a bonus token if everything is accepted.

> **Worked example:** With $\alpha = 0.8$ and $\gamma = 4$: $1 + 0.8 + 0.64 + 0.512 + 0.41 = 3.36$ tokens per step.
>
> If each draft token costs 10% of a target step, one round costs $1 + 4(0.1) = 1.4$ steps. Speedup: $3.36/1.4 = 2.4$x.
>
> An endless draft could yield at most $1/(1-0.8) = 5$ tokens, while draft cost would keep growing. So short drafts usually win, and raising $\alpha$ matters more than raising $\gamma$.

![Two panels: expected accepted tokens against draft length for four acceptance rates, and wall-clock speedup against draft length for four draft costs, each with a marked optimum.](/courses/ai-lab-interviews/speculative-decoding.svg)

**Variants without a separate full draft model:** Medusa adds prediction heads to the target. EAGLE drafts from the target's internal features with a small added network. N-gram or prompt-lookup drafting copies likely continuations from the prompt, which works well for summarizing and code editing because the output repeats the input.

# Quantization for Serving

**Weight-only (int8, int4)** is often the best first move. Going from 2 bytes to 1 halves the weight bytes read per token, so the bandwidth limit nearly doubles: a 7B model goes from 14 GB and 240 tokens/s to 7 GB and 480. Weights are converted back to bf16 just before the multiply, so the FLOPs are unchanged. It saves bytes, which is what decode is short of. The remaining risk is accuracy, especially at int4. **AWQ** is one such method: it uses activation statistics to find the weight channels that matter most and protects them.

**Weight and activation quantization** lets the multiply itself run in int8, which also speeds up compute-bound work such as prefill. It is harder because activations have large outliers. **SmoothQuant** rescales activations down and the matching weights up, which leaves the product unchanged but makes the activations easier to quantize.

**KV-cache quantization** shrinks the other large read, and matters most at long context.

The **Model Optimization Systems** track covers all of this with implementations.
