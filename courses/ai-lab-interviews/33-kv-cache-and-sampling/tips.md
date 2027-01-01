# Debugging Guide

**Cached and uncached outputs differ soon after the prompt.** Check the RoPE offset. Print it at every step: with a 16-token prompt it should be 0, then 16, 17, 18. Also check that you rotate only the *new* keys, not the cached ones again.

**The first new token is already wrong.** That token comes from prefill, so the decode offset is not to blame. Check the prefill mask and that you take the argmax at the *last* position, `logits[:, -1:]`.

**They differ only when several tokens are fed with a non-empty cache.** The mask is aligned to the left. Use `diagonal=T - s`.

**The output is one token too long or short.** Count appended tokens, not model calls. Prefill already gives you the first new token; append it at the start of the loop. The result should have $16 + 48 = 64$ tokens.

**Everything is `nan` after top-p.** A row is all `-inf`. You probably tested `cumulative >= p`, and the top token alone exceeded `p`.

**Top-p keeps less mass than `p`.** The same test, in its milder form. Use `cumulative - probs >= p` so the crossing token stays.

**Top-p keeps strange tokens.** The mask was applied in sorted order. Scatter it back using `sorted_idx`.

**The cache is 4x larger than expected.** You saved it after `repeat_interleave`. Save 2 KV heads, then expand to 8.

**The `T=0` check fails.** You set every row's best column in all rows. Use `scatter_` with `keepdim=True`.

**Sampling frequencies do not match.** Check the order: temperature, truncation, softmax, draw. Pass the `generator` to `torch.multinomial` too.

# Rapid-Fire Answers

**"Add a KV cache to this attention."**
> Compute Q, K and V for the new tokens only. Rotate Q and K at their absolute positions, starting from the cache length. Append the new K and V along the token axis and save them with `G` heads, then expand to `H` for the scores. With one query token there is no mask, because every key is in the past.

**"What breaks if you forget the RoPE offset?"**
> Each new token is treated as position 0, so every distance to a cached token is wrong. The shapes are fine and nothing crashes. Training loss will not show it either, because training does not use the cache. Comparing with uncached generation catches it.

**"Why top-p rather than top-k?"**
> Top-p adapts the number of tokens to the model's confidence. At `p = 0.9`, a confident distribution may keep one token and an uncertain one five. Top-k keeps the same number for both.

**"How would you make this production-ready?"**
> Allocate the cache once and write into slices instead of concatenating. Support batches with different lengths and stop sequences at EOS. Then use paged attention: small cache blocks with a block table, which reduces wasted memory and lets requests share a prefix.

# Variations to Expect

- **"Now batch it."** Prompts have different lengths, so you need a padding mask and a position per sequence instead of one `offset`. Watch for rows where everything is masked, which give `nan`.
- **"Now add speculative decoding."** Feed the last token plus $\gamma$ draft tokens in one call. The `diagonal=T-s` mask already handles several queries. After a rejection, cut the cache back to the accepted length.
- **"Now implement prefix sharing."** Sequences with the same prompt point at the same cache blocks and copy one only when they need to change it.
- **"Now quantize the cache."** Store int8 values plus a scale, for example one per token and head. It happens while serving, so it must be cheap. Keys often have larger outliers than values.

# Further Reading

- [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
- [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180)
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — nucleus sampling.
- [Hugging Face's generation utilities](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py) — shows how many logit filters exist in a real library.
