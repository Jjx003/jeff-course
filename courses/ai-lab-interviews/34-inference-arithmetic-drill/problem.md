# Drill: Inference Arithmetic

The serving estimates candidates are asked to produce live: *how many GPUs, how many tokens per second, what batch size fits, how much does speculation buy?*

## Conventions

- **Decimal units.** 1 GB is $10^9$ bytes, and "8k context" means 8,000 tokens here.
- **bf16** is 2 bytes per number, so a model with $x$ billion parameters weighs $2x$ GB.
- **H100**: 80 GB of memory, 3.35 TB/s (3,350 GB/s) of bandwidth, about 990 TFLOP/s dense bf16. That gives a ridge point of 295 FLOP/byte.
- **Decode is treated as bandwidth-bound**, counting weight reads only. This gives an upper limit; real cache reads lower it.
- Some answers are asked for **times 10** so they can be whole numbers: 3.4 becomes 34.

## The patterns, worked once

| Quantity | Method | Example |
|---|---|---|
| Cache per token | $2 \cdot L \cdot G \cdot d_h \cdot$ bytes, for $L$ layers, $G$ KV heads, head size $d_h$ | $2 \times 80 \times 8 \times 128 \times 2 \approx 328$ KB |
| Total cache | per token × sequences × tokens | 320 KB × 32 × 8k ≈ 82 GB |
| Batch that fits | free memory ÷ cache per sequence, rounded **down** | 40 GB ÷ 1.2 GB = 33 |
| Decode rate, batch 1 | bandwidth ÷ weight bytes | 3350 ÷ 140 ≈ 24 tokens/s |
| Percent of peak compute | batch ÷ 295 | 64 ÷ 295 ≈ 22% |
| Prefill work | 2 × parameters × prompt tokens | $2 \times 7\times10^9 \times 4096 \approx 57$ TFLOPs |
| Time to first token | prefill work ÷ achieved FLOP/s | 57 ÷ 400 ≈ 143 ms |
| GPUs needed | (weights + cache) ÷ 72 usable GB, rounded **up** | (140 + 40) ÷ 72 = 2.5 → 3 |
| Batching gain | 1 ÷ useful share of slots | 60% wasted: 1 ÷ 0.4 = 2.5x |
| Prefix sharing | (requests − 1) × shared tokens | 63 × 2000 = 126k |

**Speculative decoding:** with per-token acceptance rate $\alpha$ and draft length $\gamma$, the expected tokens per verification step are

$$1 + \alpha + \dots + \alpha^{\gamma} = \frac{1-\alpha^{\gamma+1}}{1-\alpha}$$

For $\alpha = 0.8$, $\gamma = 4$: $(1 - 0.328)/0.2 = 3.36$, so "times 10" is 34. The prompt calls these "accepted" tokens, but use this formula as it stands: it includes the one token the target model always supplies. With unlimited draft length it approaches $1/(1-\alpha)$.

## Target

85% at 20 prompts in 150 seconds, or about 7 seconds each. Work slowly at first and say the units; speed follows.

Give extra attention to token rate, batch capacity and speculative yield. Those turn "it depends" into a number.
