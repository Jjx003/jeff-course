# Inference From First Principles

Most questions about serving language models come back to one fact:

> **Generating tokens is usually limited by memory bandwidth, not arithmetic.** Each step reads every weight from the GPU's memory but does only about two operations per weight for each sequence. The compute units mostly wait for data.

Here is the arithmetic for a 7B model on an H100, which has about 3.35 TB/s of memory bandwidth (its memory is called HBM) and 990 TFLOP/s of bf16 compute:

- **Reading the weights:** $7\times10^9 \times 2$ bytes $= 14$ GB. At 3,350 GB/s that takes about 4.2 ms.
- **Doing the math:** 2 FLOPs per weight (a multiply and an add) is 14 GFLOPs. At 990 TFLOP/s that takes about 0.014 ms.

The read takes about 300 times longer. That caps one sequence at $1/0.0042 \approx 240$ tokens per second, however fast the arithmetic is.

The ratio of work to bytes is called **arithmetic intensity**:

$$\text{intensity} = \frac{\text{FLOPs}}{\text{bytes read}} \approx \frac{2B}{2} = B \ \text{FLOP/byte}$$

$B$ is the batch size. Each 2-byte weight is read once and used for 2 FLOPs *per sequence*, so serving 32 sequences together does 32 times the work for the same weight read. The H100 needs $990/3.35 \approx 295$ FLOP/byte to keep its compute busy, a threshold called the **ridge point**. Batch 1 reaches 0.3% of peak; batch 32 reaches about 11%.

Continuous batching, grouped-query attention (GQA), quantization and speculative decoding all either read fewer bytes or get more tokens from each read. Derive the sentence above and you can reason your way to them.

![A roofline plot for an H100 with prefill and several decode batch sizes placed on it by arithmetic intensity, showing batch-1 decode at well under 1% of peak.](/courses/ai-lab-interviews/roofline-decode.svg)

## Two phases, two regimes

A request first runs **prefill**: the whole prompt goes through the model in one pass. Then **decode** generates one token at a time, reusing stored keys and values from earlier tokens (the KV cache).

| | Prefill | Decode |
|---|---|---|
| Processes | the whole prompt at once | one token per sequence per step |
| Each weight read serves | every prompt token | one token per sequence in the batch |
| Arithmetic intensity | high | at most about the batch size |
| Usually limited by | compute | memory bandwidth |
| Latency metric | time to first token (TTFT) | time per output token (TPOT) |
| Effect of length | FLOPs roughly linear in prompt length, plus a quadratic attention part | each step reads the cache, which grows linearly |

![Lifecycle of one request: the prompt of S tokens goes through a single compute-bound prefill pass that writes K and V for all S positions into the KV cache; then a memory-bound decode loop runs once per token, each decode step reading all t cache entries, sampling token t+1, and growing the cache by one entry, until end of sequence.](/courses/ai-lab-interviews/request-lifecycle.svg)

The phases are different enough that large systems schedule them separately, sometimes on separate GPUs ("prefill/decode disaggregation").

## What gets asked

- Why is decoding memory-bound and prefill compute-bound?
- Walk me through what a KV cache stores and what it costs.
- What is continuous batching and what does it fix?
- Implement top-k / top-p sampling. When would you use each?
- How does speculative decoding preserve the output distribution?
- What is paged attention and what problem does it solve?
- Your p99 latency is bad but throughput is fine. What is happening?

## The metrics vocabulary

These trade against each other, so say which one you are optimizing.

- **TTFT** — time to first token. Queueing time plus prefill, so it grows with prompt length and load.
- **TPOT** / **ITL** — time per output token, or inter-token latency. Set by decode. At 20 ms, a user sees 50 tokens per second.
- **Throughput** — total tokens per second across all requests.
- **Goodput** — throughput from requests that met the latency target, or SLO (service-level objective). If a server finishes 100 requests per second but only 70 meet the target, goodput is 70.
- **p99 latency** — 99% of requests are faster than this. It describes the slow tail that an average hides.

The central tension: **larger batches raise throughput and eventually worsen each request's latency**, because every step reads more cache and does more work.
