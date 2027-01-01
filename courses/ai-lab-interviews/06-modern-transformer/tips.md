# The Whiteboard Version

If you can write this from memory, you can answer most architecture questions by pointing at it. `B` is sequences, `S` is tokens, `d` is numbers per token, and `dh` is numbers per head. `k.T` here is shorthand for swapping the last two axes; in PyTorch, write `k.transpose(-2, -1)`.

```
x = embed(ids)                        # (B, S, d)
for layer in layers:
    h = rmsnorm(x)
    q, k, v = Wq(h), Wk(h), Wv(h)     # GQA: k, v are narrower
    q, k, v = split_heads(q, k, v)    # (B, heads, S, dh)
    q, k = rope(q, pos), rope(k, pos) # never applied to v
    k, v = repeat_kv(k, v, groups)
    a = softmax(q @ k.T / sqrt(dh) + causal_mask) @ v
    x = x + Wo(merge_heads(a))
    x = x + swiglu(rmsnorm(x))
x = rmsnorm(x)                        # final norm: pre-norm needs it
logits = x @ embed.weight.T           # if tied
```

# Rapid-Fire Answers

**"Why divide by sqrt(d_k)?"**
> A score adds up `d_k` products. If the entries have unit variance, the score has variance `d_k`, so its typical size is `sqrt(d_k)`. Without scaling, wider heads give larger scores, softmax puts nearly all its weight on one key, and its gradient vanishes. Dividing by `sqrt(d_k)` restores unit variance.

**"Pre-norm or post-norm, and why?"**
> Pre-norm. Each sublayer normalizes its own input and adds its output to the residual stream, so gradients have a direct additive path to early layers. That makes deep stacks much easier to train. The stream itself is never rescaled and tends to grow, so you need a final norm before the head.

**"RMSNorm versus LayerNorm?"**
> RMSNorm divides by the root mean square and drops the mean subtraction and the bias. In experiments, models train about as well without them. It saves computing a mean, and `d` parameters per norm. Compute it in fp32 even in a bf16 model.

**"Ways of encoding position?"**
> Four families: sinusoidal absolute, learned absolute, relative bias (T5 buckets, ALiBi slopes), and rotary. RoPE is the default. It rotates Q and K by an angle proportional to position, so scores depend on the distance between tokens. It has no parameters, and can be stretched to longer context by scaling the base or interpolating positions.

**"MHA, MQA, GQA?"**
> They differ in how many key/value heads they store. Every decoding step reads the whole KV cache, so its size limits speed. MHA has one KV head per query head. MQA has one in total: an `H`-fold saving with a real quality loss. GQA shares each KV head among a group of query heads, often with 8 KV heads, and keeps most of the quality and most of the saving.

**"GQA versus MLA?"**
> Both shrink the KV cache. GQA stores fewer heads, so the cache scales with `G/H`. MLA stores one compressed vector per token, from which every head's K and V could be rebuilt. At inference the expansion matrices are folded into the query and output projections, so K and V are never actually rebuilt. Position goes in a small separate rotary key, because a position-dependent rotation would prevent that folding. DeepSeek-V3 caches 576 elements per token per layer, against 2048 for 8 KV heads of dimension 128, and DeepSeek reports quality at or above MHA. The price is a more complex implementation.

**"How many parameters in a transformer?"**
> Per layer, `4d^2` for the four attention matrices and `8d^2` for the FFN. Over `L` layers that is `12 * L * d^2`, plus `V * d` for the embeddings, and another `V * d` if the output head is not tied.

# Traps

- **Applying RoPE to V.** Position should affect which tokens you read, not what they hand over. Rotate only Q and K.
- **Masking after the softmax.** The rows stop summing to 1, and future scores still influence the weights through the softmax denominator.
- **Forgetting the final norm** in a pre-norm model. It trains, but the logits are badly scaled and quality is quietly worse.
- **`view` after `transpose` without `contiguous`.** Transpose changes the order in which memory is read without moving it, and `view` cannot merge axes that are no longer adjacent in memory. `reshape` works because it copies when it has to.
- **Saying "attention is O(n^2) so long context is impossible."** It is quadratic in *compute* over a whole sequence. At inference the tighter limit is often KV-cache *memory*, which grows linearly with length. Say which one you mean.

# Further Reading

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) and [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — the RoPE paper.
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [nanoGPT](https://github.com/karpathy/nanoGPT) — read `model.py` end to end. It is about 300 lines and close to what interviewers expect you to have in your head.
