# Rapid-Fire Answers

**"Why is decoding memory-bound?"**
> Each step reads every weight, 2 bytes in bf16, and does 2 FLOPs with it per sequence. So intensity is about the batch size in FLOP/byte, and lower once cache reads count. An H100 needs about 295 to keep its compute busy, so batch 32 reaches at most about 11% of peak. Prefill uses each weight read for every prompt token, so it is normally compute-bound.

**"What is continuous batching?"**
> Scheduling after every decode step instead of every batch. A finished sequence leaves at once and a queued one takes its slot. With one 2,000-token request among 31 short ones, static batching uses about 5% of its slots. Reported gains reach 10–20x when output lengths vary that much.

**"What does paged attention solve?"**
> Wasted reservations, not entry size. Reserving 4,096 slots for a request that stops at 100 wastes 98%. Small blocks plus a block table let each sequence use only what it needs, and let sequences share prefix blocks with copy-on-write.

**"How does speculative decoding keep the output distribution exact?"**
> Accept a draft token with probability `min(1, p_target/p_draft)`. On rejection, sample from the normalized `max(0, p_target - p_draft)`. Accepted and replacement tokens together add up to exactly the target's probabilities. It is fast because checking several tokens needs only one read of the weights.

**"Top-k or top-p?"**
> Usually top-p. A fixed `k` keeps too many tokens when the model is confident and too few when it is not. Top-p chooses the count from the distribution.

**"Throughput is fine but p99 latency is bad. What is happening?"**
> First suspect long prefills blocking decode: one 8k prompt can freeze every active stream for hundreds of milliseconds. Chunked prefill fixes that. Then check queueing time, batches grown past the latency budget, and requests evicted and restarted because the KV cache filled. I would split the p99 into TTFT and TPOT to tell these apart.

# Traps

- **Saying "attention is O(n^2), so long context is slow"** without naming the phase. Prefill attention is quadratic in prompt length. Each cached decode step is linear, and the usual limits are cache memory and bandwidth.
- **Saying intensity *equals* the batch size.** That counts only weight reads. At 32k context and batch 32, a 70B model's cache cuts it from 32 to about 9.
- **Calling speculative decoding an approximation.** The distribution is exact. Only the speed depends on the draft.
- **Optimizing throughput when asked about latency.** Name your metric, and mention goodput.
- **Quoting cache size per sequence and stopping there.** Multiply by the batch.
- **Treating weight-only quantization as a FLOP saving.** It saves bytes.

# Further Reading

- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — the vLLM paper.
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) — where continuous batching was introduced.
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — the exactness proof is short and worth reading.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — nucleus sampling.
- [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
- The **Model Optimization Systems** track: modules on KV-cache serving, continuous batching, and speculative decoding, with implementations.
