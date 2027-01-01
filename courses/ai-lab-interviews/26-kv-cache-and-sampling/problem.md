# KV Cache and Sampling

Two common inference prompts in one module. "Now add a KV cache" is the standard follow-up to an attention question, and "implement top-p sampling" is often asked on its own.

## What to implement

1. `Attention.forward` with cache support: join past and new keys and values, and apply RoPE (rotary position embedding) at the **correct absolute position**.
2. `generate_cached`: run the prompt once (prefill), then feed one token at a time (decode).
3. `apply_temperature`, `top_k_filter`, `top_p_filter`, `sample`.

## The shapes

The model has `D_MODEL` 64, 8 query heads, 2 key/value heads and 8 numbers per head. Axes are (batch, heads, tokens, numbers per head).

| | Prefill, 16-token prompt | First decode step |
|---|---|---|
| input `x` | `(1, 16, 64)` | `(1, 1, 64)` |
| `q` | `(1, 8, 16, 8)` | `(1, 8, 1, 8)` |
| new `k`, `v` | `(1, 2, 16, 8)` | `(1, 2, 1, 8)` |
| cached `k`, `v` after the step | `(1, 2, 16, 8)` | `(1, 2, 17, 8)` |
| scores | `(1, 8, 16, 16)` | `(1, 8, 1, 17)` |

The cache grows along the token axis, `dim=2`, and keeps 2 heads. Expand to 8 only when computing scores.

## The invariant that defines correctness

> **Cached generation must produce exactly the same tokens as uncached generation.**

The script generates 48 tokens greedily both ways and compares them one by one. A cache saves work; it must not change the answer. (On large models in low precision, rounding differences can occasionally flip a near-tie. Here the tokens must match.)

## The bug this module is really about

RoPE rotates each query and key by an angle set by its position in the sequence. During prefill, token $i$ of the input is at position $i$, so nothing can go wrong.

After a 16-token prompt, the next token is at position 16. But you feed it as a tensor with one token, so its index *inside that tensor* is 0. Rotate by 0 and the model thinks the token sits at the very start.

Attention depends on the distance between query and key. The previous token, at position 15, should be 1 step behind. With the bug, it appears to be 15 steps *ahead*. The shapes are right and nothing crashes, but the outputs are wrong.

The script runs the same token through the same cache at offset 0 and offset 16, checks that the logits differ, and prints the gap to stderr.

## The mask subtlety

A causal mask stops tokens from seeing later ones. During one-token decode there are no later tokens, since every cached key is in the past, so **no mask is needed**.

You need a mask when several query tokens arrive together. If some keys are already cached, line it up with the *end* of the key sequence, because the new queries are the last tokens. Aligning it to the start is another common KV-cache bug.
