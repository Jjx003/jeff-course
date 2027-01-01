# The Numbers to Memorize

| Fact | Value | Condition |
|---|---|---|
| Parameters per layer | $12d^2$ | full attention, $8d^2$ FFN |
| Training FLOPs | $6ND$ | excludes attention scores |
| Inference FLOPs per token | $2N$ | excludes attention scores |
| bf16 weights | 2 bytes/param | |
| Adam training state | 16 bytes/param | fp32, or bf16 with an fp32 master; before activations |
| H100 peak in bf16 | ~990 TFLOP/s | SXM version, dense math |
| H100 memory bandwidth | ~3.35 TB/s | SXM version |
| H100 memory | 80 GB | |
| Planning MFU | 30–50% | an assumption; measure when you can |
| Loss of a uniform guess | $\ln V\approx10.4$ | $V=32{,}000$ |

# Worked Answers

**"Can I fully fine-tune a 7B on one 80 GB GPU?"**
> Not with standard Adam. Sixteen bytes per parameter is 112 GB before activations. With 8-bit moments it is $4+2+2+1+1=10$ bytes, or 70 GB. That leaves 10 GB for activations, so I would need a small batch and checkpointing. LoRA is easier: the frozen bf16 base is 14 GB, and the trainable state is often well under 1 GB.

**"How many H100s to serve Llama-2-70B at 32k context, batch 16?"**
> Weights are 140 GB in bf16. The cache is $2\times80\times8\times128\times2$ bytes, or 0.33 MB, per token. Times 32,768 tokens and 16 sequences, that is about 172 GB. The total is 312 GB. Four GPUs have 320 GB, which leaves almost nothing for working memory. At 90% usable memory I need $312/72$, so five; the way the model is split may require more. Int8 weights or a quantized cache would lower that.

**"How long to train a 7B on 1T tokens with 256 H100s?"**
> Work is $6\times7\times10^9\times10^{12}=4.2\times10^{22}$ FLOPs. Assuming 40% MFU, speed is $256\times9.9\times10^{14}\times0.4=1.0\times10^{17}$ FLOP/s. That gives $4.2\times10^5$ seconds, about five days, without downtime.

**"What is the largest model I can fully fine-tune on 80 GB?"**
> If I reserve 20 GB for activations, 60 GB remains. At 16 bytes per parameter that is about 3.75B; at 10 bytes with 8-bit Adam, about 6B. The reserve is my assumption and depends on batch size and sequence length.

# Traps

- **Saying mixed precision halves training memory.** In the setup here, per-parameter state stays at 16 bytes. Activations stored in bf16 do shrink.
- **Forgetting attention work at long context.** The extra fraction is about $S/(12d)$ with a causal mask.
- **Using peak speed as real speed.** Apply an MFU and say that it is assumed.
- **Mixing bits and bytes.** int4 is 4 bits, or half a byte.
- **Mixing $10^9$ and $2^{30}$.** Choose decimal GB and say so.
- **Forgetting batch size in the KV cache.** The formula without $b$ is for one sequence.
- **Treating "fits" as "works".** Serving and training also need working memory and some spare room.

# Further Reading

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): estimates for training and serving, with the hardware reasoning.
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): a short treatment of inference.
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198): a detailed count of saved activations.
- The **Model Optimization Systems** track in this library covers serving in more depth.
