# The Cache

## What is stored

Each layer stores the keys and values of every token so far. Queries are not stored, because only the newest token's query is needed.

```python
if past_k is not None:
    k = torch.cat([past_k, k], dim=2)   # join along the token axis
    v = torch.cat([past_v, v], dim=2)
new_cache = (k, v)
```

The shape is `(B, G, S, d_h)`: batch, KV heads, tokens, numbers per head. After a 16-token prefill it is `(1, 2, 16, 8)`; one more token makes it `(1, 2, 17, 8)`.

**Pitfall:** With grouped-query attention, cache the $G = 2$ KV heads, not the $H = 8$ query heads. `repeat_interleave` expands 2 to 8 *after* you save the cache. Save the expanded version and the results are still right, but the cache is 4x larger and GQA's benefit is gone.

> **Worked example (bytes per token):** 2 tensors (K and V) × 4 layers × 2 heads × 8 numbers × 2 bytes (bf16) $= 256$ bytes. The same formula for 80 layers, 8 KV heads and head dimension 128 gives $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes. The script prints both. (It quotes bf16 size by convention; the model itself runs in fp32.)

`cat` copies the whole cache every step. Production code allocates the full length once and writes into slices. `cat` is clearer in an interview; say that you know the difference.

## The offset

```python
q = apply_rope(q, cos, sin, offset)
k = apply_rope(k, cos, sin, offset)
```

`offset` is the number of tokens already cached, which is also the absolute position of the first new token. Rotate `k` *before* joining it to the past: cached keys were already rotated when they were created, and rotating them again is a bug.

Trace `generate_cached` with a 16-token prompt:

| Call | Tokens fed | `offset` | Cache after |
|---|---|---|---|
| prefill | 16 prompt tokens | 0 | 16 |
| decode 1 | 1st new token | 16 | 17 |
| decode 2 | 2nd new token | 17 | 18 |

Inside the loop, append the new token to `ids` first. Then `ids.shape[1]` is 17, so `offset = ids.shape[1] - 1 = 16`. Say this out loud when you implement it; it is the detail an interviewer is waiting for.

## The mask

Let $s$ be the number of new query tokens and $T$ the total number of keys, cached plus new. (In the sampling section $T$ means temperature.) The general mask is

```python
mask = torch.ones(s, T, dtype=torch.bool).tril(diagonal=T - s)
```

`True` means "may attend". Suppose 3 tokens are cached and 2 arrive together, so $s=2$, $T=5$ and the diagonal is 3:

```
              key:  0 1 2 3 4
query at pos 3:     1 1 1 1 0     sees 0..3, not 4
query at pos 4:     1 1 1 1 1     sees 0..4
```

A plain `tril()` would let the first query see only key 0, hiding most of the cache.

**Key idea:** One expression covers every case. With $s = T$ (prefill) the diagonal is 0, an ordinary causal mask. With $s = 1$ (decode) the row is all ones, so you can skip it. In between, it handles chunked prefill.

## The complexity change

Count the tokens pushed through the model to generate 48 tokens from a 16-token prompt:

- **Uncached:** the whole prefix each step, $16 + 17 + \dots + 63 = 48 \times (16+63)/2 = 1{,}896$.
- **Cached:** 16 in prefill, then one per step: $16 + 48 = 64$.

About 30x fewer. In general, with $t$ tokens so far and $n$ generated:

| | Per step | Total for $n$ tokens |
|---|---|---|
| Uncached | $O(t^2)$ attention + $O(t)$ FFN | $O(n^3)$ |
| Cached | $O(t)$ attention + $O(1)$ FFN | $O(n^2)$ |

The measured speedup here is smaller than 30x because the model is tiny and Python overhead dominates. At production sizes the cache is essential.

# Sampling

Each function takes logits of shape `(B, V)`, one row of $V$ vocabulary scores per sequence, and returns the same shape. Removed tokens are set to $-\infty$, because $e^{-\infty} = 0$: softmax then gives them zero probability and rescales the rest to sum to 1.

## Order of operations

Penalties, then temperature, then truncation, then renormalize.

**Pitfall:** Top-p measures probabilities, and temperature changes them. Take logits `[4, 3, 2, 1, 0]` and $p = 0.9$. At $T = 1$ the cumulative probabilities are 0.64, 0.87, 0.96, so 3 tokens are kept. At $T = 2$ they are 0.43, 0.69, 0.85, 0.94, so 4 are kept. Applying top-p first uses the wrong distribution. (Top-k alone is unaffected, because temperature never changes the ranking.)

This module has no penalties. `sample` applies temperature, top-k, top-p, softmax, then one random draw. Since top-p runs second, it sees the distribution left after top-k.

## Temperature

$$p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

$z_i$ is token $i$'s logit, $T$ the temperature and $p_i$ the resulting probability. For logits `[4, 3, 2, 1, 0]`, the probability of the top token is:

| $T$ | Logits after dividing | Top probability |
|---|---|---|
| 0.5 | 8, 6, 4, 2, 0 | 0.865 |
| 1 | 4, 3, 2, 1, 0 | 0.636 |
| 2 | 2, 1.5, 1, 0.5, 0 | 0.429 |

Dividing by a small $T$ stretches the gaps between logits, so the leader wins more often. The script also prints **entropy**, a measure of how spread out the distribution is: it rises from 0.46 to 1.00 to 1.39 nats.

At $T = 0$ you cannot divide. Return the greedy result instead: logit 0 at each row's largest entry and $-\infty$ elsewhere.

**Pitfall:** Do this per row. If row 0's best token is 1 and row 1's is 0, then `out[..., logits.argmax(-1)] = 0` sets columns 1 *and* 0 in *both* rows. Use `scatter_` with `argmax(dim=-1, keepdim=True)`, which has shape `(B, 1)` and sets one entry per row.

**Gotcha:** A positive temperature **never changes which token is most likely**, because dividing by it preserves order. So temperature cannot fix a model that is confidently wrong.

## Top-k

Keep the $k$ largest logits, mask the rest to $-\infty$.

```python
threshold = logits.topk(k, dim=-1).values[..., -1:]   # k-th largest, shape (B, 1)
logits = logits.masked_fill(logits < threshold, float("-inf"))
```

For `[4, 3, 2, 1, 0]` with $k=3$ the threshold is 2, leaving `[4, 3, 2, -inf, -inf]`. Softmax gives 0.665, 0.245, 0.090, the frequencies the script expects from 20,000 draws.

Using `<` rather than `<=` keeps tokens that tie with the threshold, so an exact tie can leave more than $k$. With `<=` you would remove the $k$-th token itself.

Return the logits unchanged when $k$ is 0 (meaning "off") or at least the vocabulary size.

## Top-p (nucleus)

Keep the smallest set of tokens whose cumulative probability reaches $p$.

```python
sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
probs = sorted_logits.softmax(dim=-1)
cumulative = probs.cumsum(dim=-1)

remove = cumulative - probs >= p      # the mass BEFORE this token
remove[..., 0] = False                # always keep the top token
to_remove = remove.scatter(-1, sorted_idx, remove)
logits = logits.masked_fill(to_remove, float("-inf"))
```

Work through $p = 0.9$:

| Token (sorted) | `probs` | `cumulative` | mass before | remove? |
|---|---|---|---|---|
| 1st | 0.60 | 0.60 | 0.00 | no |
| 2nd | 0.20 | 0.80 | 0.60 | no |
| 3rd | 0.12 | 0.92 | 0.80 | no |
| 4th | 0.05 | 0.97 | 0.92 | yes |
| 5th | 0.03 | 1.00 | 0.97 | yes |

Three details to get right:

- **The shift.** The third token is the one that *crosses* 0.9, and it must stay. Testing `cumulative >= p` would remove it and leave only 0.80. The question is whether you had enough *before* this token.
- **Always keep the top token.** With the naive `cumulative >= p` test, a top token at 0.97 would be removed along with everything else, and softmax over a row of `-inf` returns `nan`. The shift already prevents this for any $p > 0$, since the mass before the first token is 0. Forcing index 0 to stay also covers $p = 0$.
- **Undo the sort.** `remove` is in sorted order, but the logits are in vocabulary order. `scatter` writes `remove[j]` to position `sorted_idx[j]`, putting each flag back on its own token.

## Why top-p over top-k

The script compares two distributions at $p = 0.9$:

- **Confident**, logits `[10, 1, 0.5, 0.2, 0]`: the top token has about 0.9997, so **1** token is kept.
- **Uncertain**, logits `[1, 0.95, 0.9, 0.85, 0.8]`: probabilities run from 0.22 to 0.18. The first four total only 0.82, so all **5** are kept.

Top-k with any fixed $k$ below the vocabulary size keeps the same number for both: too many for the first or too few for the second. Top-p adapts, and the argument is more convincing with the numbers attached.
