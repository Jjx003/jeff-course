# The Lines That Matter

## Attention by hand, with two tokens

Attention is a weighted average. Each token scores the tokens it may look at, turns the scores into weights that sum to 1, and averages their values using those weights.

Take one sequence, one head, two tokens, and one number per token (`dh = 1`, so dividing by `sqrt(dh)` changes nothing):

```python
q = [1, 1]         # what each token is looking for
k = [0, 1.0986]    # what each token advertises (1.0986 is ln 3)
v = [10, 20]       # what each token hands over if chosen
```

**1. Score.** Entry `[i, j]` is `q[i] * k[j]`. Row `i` is the token asking; column `j` is the token being looked at.

```text
           key 0   key 1
query 0  [   0     1.0986 ]
query 1  [   0     1.0986 ]
```

**2. Mask.** Token 0 must not see token 1, which is in its future. Replace that one score with `-inf`, so row 0 becomes `[0, -inf]`.

**3. Softmax along each row.** Exponentiate, then divide by the row total.

- Row 0: `exp` gives `[1, 0]`, so the weights are `[1, 0]`.
- Row 1: `exp` gives `[1, 3]`, so the weights are `[0.25, 0.75]`.

**4. Average the values.**

- Token 0: `1 * 10 + 0 * 20 = 10`.
- Token 1: `0.25 * 10 + 0.75 * 20 = 17.5`.

**Why mask before the softmax?** Zeroing the weight afterwards would leave row 0 as `[0.25, 0]`. It no longer sums to 1, and the 0.25 was still computed using the future token's score.

## The same steps in PyTorch

Real code does this for every sequence and head at once. The first two axes, `(B, H)`, just come along; the matmul works on the last two. Everything else in this module is scaffolding around these lines:

```python
scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)   # (B, H, S, S)
scores = scores.masked_fill(~mask, float("-inf"))
probs  = scores.softmax(dim=-1)
out    = probs @ v                                        # (B, H, S, dh)
```

Reading them as a contract:

- **`k.transpose(-2, -1)`** turns `(B, H, S, dh)` into `(B, H, dh, S)`. Then `(S, dh) @ (dh, S)` gives `(S, S)`: one dot product per query-key pair.
- **`~mask`** is there because the two conventions are opposite. Our mask says `True` = allowed, while `masked_fill` overwrites wherever it sees `True`. The `~` flips allowed into blocked.
- **`dim=-1`** is the key axis, so each query's weights sum to 1. `dim=-2` has the same output shape and is wrong.
- **`math.sqrt(head_dim)`** uses the per-head size, not `d`. With `dh = 4`, a raw dot product of 4 becomes `4 / 2 = 2`. Longer vectors add up more terms, and this keeps their typical score size from growing with `dh`.

In math notation, those lines are:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}} + M\right)V$$

$M_{ij}$ is $0$ where query $i$ may see key $j$ ($j \le i$) and $-\infty$ where it may not. This additive $M$ does the same job as the boolean `mask`, but is not the same tensor.

![Data-flow diagram of one causal attention layer with tensor shapes on every edge: hidden states (B, S, d) projected to queries, keys and values, QK transpose of shape (B, H, S, S), division by the square root of d_h, the causal mask adding minus infinity above the diagonal, softmax over keys, multiplication by V giving (B, H, S, d_h), and a final head merge and output projection back to (B, S, d).](/courses/ai-lab-interviews/attention-dataflow.svg)

## First, what a reshape actually is

The reshape below is the step people fumble, and it is much easier once you know what these operations do to memory rather than just what they do to shapes.

A tensor is two things: **one flat block of numbers** laid end to end, and a small description of how to read it. That description is the shape plus a set of **strides** — how many numbers to skip to take one step along each axis. A `(2, 3)` tensor holding `[a b c d e f]` has strides `(3, 1)`: step 3 to move down a row, step 1 to move across a column. Nothing about "rows" and "columns" exists in memory; it is bookkeeping on top of a flat list.

That gives you three operations worth telling apart:

- **`view`** hands back a new shape over *the same memory*, with no copying. It is free. It only works when the new shape can be read off the existing flat order — which is why it can split an axis, like turning `(B, S, d)` into `(B, S, H, dh)`, but cannot invent an order the data is not already in.
- **`transpose`** swaps two axes by swapping their *strides*. Also free, and also no data moves — you are just changing the walking instructions. But the result is no longer laid out in plain row-major order, and that is exactly what **non-contiguous** means.
- **`.contiguous()`** does the copy: it walks the tensor in its current logical order and writes a fresh flat block that matches. It costs a real memory copy, which is why nobody calls it unless something demands it.

Now the rule that catches everyone: `view` needs contiguous memory, and `transpose` destroys contiguity. So `transpose(...).view(...)` raises an error, while `transpose(...).contiguous().view(...)` works — and `.reshape()` is the convenience wrapper that copies only if it has to.

## The head reshape, in detail

This is where most people lose time in an interview, so it is worth having the exact incantation cached.

Start with two tokens of four numbers each, to be split into two heads (`S=2, d=4, H=2, dh=2`):

```text
token 0: [0 1 | 2 3]
token 1: [4 5 | 6 7]

wanted   head 0: token 0 -> [0 1], token 1 -> [4 5]
         head 1: token 0 -> [2 3], token 1 -> [6 7]
```

Each head gets a slice of **every** token. The code cuts at the bar, then puts heads first:

```python
# (B, S, d) -> (B, S, H, dh) -> (B, H, S, dh)
q = q.view(B, S, H, head_dim).transpose(1, 2)
```

Skipping the transpose and writing `view(B, H, S, head_dim)` would give head 0 `[0 1], [2 3]`: both halves of token 0, and nothing from token 1.

Two separate operations, and each is load-bearing:

- **`view(B, S, H, head_dim)`** splits the last axis. This works because the projection laid out the heads contiguously along `d` — head `h` owns channels `[h*dh, (h+1)*dh)`. The direct `view(B, H, S, head_dim)` slices along the *sequence* axis instead. That is a silent, plausible-looking bug that trains to garbage.
- **`transpose(1, 2)`** moves heads ahead of sequence, so the subsequent matmul batches over `(B, H)` and operates on `(S, dh)` matrices.

Coming back:

```python
# (B, H, S, dh) -> (B, S, H, dh) -> (B, S, d)
out = out.transpose(1, 2).contiguous().view(B, S, d)
```

**Pitfall:** The `.contiguous()` is required, for the reason in the primer above: `transpose` only permuted strides, so the numbers are no longer in row-major order, and `view` refuses to work on memory laid out that way. `.reshape()` would also do, since it copies when it has to — but being able to say *why* a copy is needed is what the question is actually testing.

## Building the mask

```python
mask = torch.ones(S, S, dtype=torch.bool, device=device).tril()
```

For three tokens (`1` = `True` = allowed):

```text
         key 0  1  2
query 0      1  0  0
query 1      1  1  0
query 2      1  1  1
```

Read across a row: query 1 may see tokens 0 and 1, but not 2.

**Gotcha:** `tril` keeps the lower triangle including the diagonal, which is what you want: query $i$ may attend to keys $0..i$, itself included. `tril(diagonal=-1)` would exclude the current token, and a model that cannot see its own position is a subtly different and much worse model.

Broadcasting: the mask is $(S, S)$ and the scores are $(B, H, S, S)$, so it broadcasts across batch and heads for free. Register it as a buffer rather than rebuilding it per forward pass; in real implementations it is `register_buffer(..., persistent=False)` so it does not bloat the checkpoint.

## Testing causality properly

> **Key idea (the causality test):** A shape test cannot catch a mask that is off by one. A behavioral test can: change the input at position $t$ — every output at positions $< t$ must stay the same (the script allows a difference below `1e-6`).
>
> If output $t-1$ moves when input $t$ changes, information flowed backward in time. In an autoregressive LM that is catastrophic and nearly invisible: training loss drops beautifully, because the model is peeking at the answer, and generation is incoherent. This is the single most valuable test in the module and the thing to mention unprompted in an interview.

## GQA implementation

Project K and V to $G$ heads instead of $H$, then expand before the score matmul:

```python
# k: (B, G, S, dh) -> (B, H, S, dh)
k = k.repeat_interleave(n_rep, dim=1)
```

**Gotcha:** `repeat_interleave` and not `repeat`. The distinction matters: with $H=8, G=2$, `repeat_interleave(4)` gives head order `[0,0,0,0,1,1,1,1]` while `repeat` gives `[0,1,0,1,0,1,0,1]`. Both produce correct-looking shapes. Only one matches the grouping the weights were trained with, and it is the interleaved one — query heads are grouped contiguously.

A common production form is `expand` on a new axis followed by `reshape`. The `expand` is a free broadcast view, but the `reshape` usually copies: merging the $G$ axis with a stride-0 repeat axis cannot be expressed as strides unless $G = 1$ or the repeat count is 1. So it generally uses as much memory as `repeat_interleave`. To avoid that explicit copy, keep the repeat axis separate and let the matmul broadcast over it, or use a kernel that accepts $G$ KV heads directly.

## What the KV cache costs

![Two panels. Left: KV cache per sequence against context length for MHA, GQA and MQA on Llama-2-70B geometry, all straight lines on a log-log plot. Right: total KV cache against number of concurrent sequences at 4k context, crossing available HBM well before batch 64 for MHA.](/courses/ai-lab-interviews/kv-cache-growth.svg)

During generation, each layer keeps the K and V vectors of every past token. Count the numbers stored for **one token in one layer** of GQA with 8 KV heads of size 128, in bf16 (2 bytes per number):

```text
2 tensors (K and V) * 8 heads * 128 numbers * 2 bytes = 4,096 bytes
```

In symbols:

$$\text{bytes} = 2 \times G \times d_h \times \text{dtype bytes}$$

The count uses $G$, not $H$, because only the KV heads before `repeat_kv` need storing. Multiply by tokens and layers for one sequence, then by batch size. For a 32-layer model with $d_h = 128$ in bf16:

| Attention | $G$ | Bytes/token/layer | 4096 tokens, 32 layers |
|---|---|---|---|
| MHA, $H=32$ | 32 | 16,384 | 2.1 GB |
| GQA, $G=8$ | 8 | 4,096 | 0.54 GB |
| MQA | 1 | 512 | 0.07 GB |

**Key idea:** At batch 64, MHA needs 134 GB of cache — more than an H100 has, before the weights. GQA brings it to 34 GB. That single table is the entire argument for GQA, and it is the kind of number that makes a technical discussion go well.
