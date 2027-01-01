# Attention

## What attention is for

A block does two different jobs, and separating them is worth doing before any formula appears.

The feed-forward network processes each position on its own: it takes the vector at position 7 and returns a new vector at position 7, having never looked at position 6. Stack a hundred of those and position 7 still knows nothing about the rest of the sentence. But predicting the next token needs the rest of the sentence — "it" refers to a noun somewhere earlier, a verb agrees with a subject twenty tokens back, a closing bracket matches an opening one.

So one component in the block has to move information *between* positions. That component is attention, and everything below answers a single question: which positions should each position pull from, and how much?

## Everything attends to everything

Start with the crudest thing that could work. Let every position look at every other position and average what it finds.

That is nearly right, and the "nearly" is the entire design. A flat average is useless — it mixes every position in equally, and most positions are irrelevant to any particular one. What you want is a **weighted** average, where the weight says how relevant position $j$ is to position $i$.

So for every ordered pair $(i, j)$ you need one number: how much should $i$ take from $j$? For a sequence of length $S$ that is an $S \times S$ table of scores — one row per position doing the looking, one column per position being looked at. That table is attention: its expressive power, and its quadratic cost.

## Query, key, value

Where do the scores come from? They are learned. Each position projects its own hidden state three ways, through three learned matrices:

- **query** $q_i$ — what position $i$ is looking for;
- **key** $k_j$ — what position $j$ advertises about itself, the thing queries get matched against;
- **value** $v_j$ — what position $j$ hands over if it gets selected.

The names come from dictionary lookup and the analogy is worth taking literally. In Python, `d[key]` compares your query against the stored keys and returns the one matching value. Attention does the same lookup *softly*: every key gets a match score, nothing is all-or-nothing, and what comes back is a blend of all the values weighted by how well each key matched.

Splitting "what I advertise" ($k$) from "what I hand over" ($v$) is the part people skip when they explain this. It earns its keep: a token can be easy to find for one reason and useful for an entirely different one.

## Scoring one pair

The match score between query $i$ and key $j$ is their dot product $q_i \cdot k_j$. A dot product is large when two vectors point the same way, so "$j$ matches $i$" becomes "their vectors point in a similar direction" — and training shapes $W_Q$ and $W_K$ so that positions which ought to attend to each other end up aligned.

Stack every query as a row of $Q$ and every key as a row of $K$, and all $S^2$ scores at once are the matrix product $QK^{\top}$: one row per query, one column per key. That is the table from the previous section, computed in a single matmul.

## From scores to weights

Raw dot products are arbitrary real numbers. Applying softmax across each row turns them into weights that are non-negative and sum to 1, so what follows is an honest weighted average whose scale does not drift with sequence length.

The output at position $i$ is then

$$\mathrm{out}_i = \sum_j w_{ij}\, v_j$$

a weighted average of value vectors — and for all positions at once, that sum is the matrix product $W V$. Which gives the formula everyone quotes.

![One position attending over the five before it: each token's weight drawn as a bar, arrows to the output thickening with the weight, and below, the full lower-triangular table of every position's weights over every position it may see.](/courses/ai-lab-interviews/attention-weighting.svg)

## Scaled dot-product attention

$$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V$$

Read left to right, it is exactly the steps above: score every pair ($QK^{\top}$), keep those scores in a sane range ($/\sqrt{d_k}$, justified below), forbid the pairs that must not talk ($+M$, the causal mask), normalise each row into weights (softmax), and take the weighted average of the values ($\cdot\,V$).

Shapes, which you should be able to recite:

| Tensor | Shape |
|---|---|
| Input $x$ | $(B, S, d)$ |
| $Q, K, V$ after projection | $(B, S, d)$ |
| After head reshape | $(B, H, S, d_h)$ where $d_h = d/H$ |
| Scores $QK^{\top}$ | $(B, H, S, S)$ |
| Output before merge | $(B, H, S, d_h)$ |
| Output after merge and $W_O$ | $(B, S, d)$ |

Read the axes as array indices. $B$ is the number of sequences in the batch, $S$ the number of tokens, $d$ the numbers stored per token, and $H$ the number of heads (independent attention tables). So `scores[b, h, i, j]` means: in sequence `b`, head `h`, how well does the query at token `i` match the key at token `j`? In Python, $QK^{\top}$ is `Q @ K.transpose(-2, -1)`: the transpose swaps only the last two axes, and `@` treats the earlier ones as a batch. Softmax uses `dim=-1` because each query's weights must sum to 1 across the keys `j`.

> **Worked example (one query, by hand):** Take the second token of three, with scaled scores `[2, 1, 5]`. The third token is in the future, so the mask turns the row into `[2, 1, -inf]`. Softmax gives about `[0.731, 0.269, 0]`. If the values are the single numbers `[10, 20, 30]`, the output is $0.731 \cdot 10 + 0.269 \cdot 20 \approx 12.7$. Real values are vectors of length $d_h$, and the same weights apply to every component.

![Three panels. Left: standard deviation of attention logits against head dimension, growing as the square root of head dimension without scaling and staying flat with it. Middle: mean maximum softmax probability, approaching 1.0 without scaling. Right: the summed softmax Jacobian, collapsing toward zero without scaling.](/courses/ai-lab-interviews/attn-softmax-scaling.svg)

## Why divide by $\sqrt{d_k}$

The short answer is variance control, but the argument has four steps and it is worth walking all four, because interviewers ask follow-ups at each one.

**Step 1 — what a score actually is.** One score is a dot product between a query and a key: $q\cdot k = \sum_{i=1}^{d_k} q_i k_i$, a sum of $d_k$ separate products. So the question "how big is a typical score?" is really "how big is a sum of $d_k$ random terms?"

**Step 2 — how big that sum gets.** Suppose each $q_i$ and $k_i$ is independent with mean 0 and variance 1, which is roughly what initialisation and normalisation arrange. Then each product $q_i k_i$ has mean $\mathbb{E}[q_i]\mathbb{E}[k_i] = 0$ and variance $\mathbb{E}[q_i^2]\mathbb{E}[k_i^2] = 1$.

Now the step people skip: for independent terms, **variances add**. So

$$\mathrm{Var}(q \cdot k) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k$$

Standard deviations do *not* add — you take the square root at the end. A typical score is therefore around $\pm\sqrt{d_k}$, not $\pm d_k$ and not $\pm 1$. At $d_k = 128$ that is about $\pm 11$, which is a much larger number than it looks like it should be.

**Step 3 — why large logits break the softmax.** Softmax exponentiates. If two logits differ by 11, their probabilities differ by a factor of $e^{11} \approx 60{,}000$, so one entry takes essentially all the mass and the rest get essentially none. The distribution has **saturated**: it is one-hot in all but name.

**Step 4 — why saturation stops learning.** Training needs to know how the weights respond when a score is nudged. Write $z$ for one row of scores and $p$ for the weights softmax makes from it. The **Jacobian** is the table of all those responses: entry $(j, i)$ says how fast weight $p_j$ changes as score $z_i$ changes. For softmax it is

$$\frac{\partial p_j}{\partial z_i} = \begin{cases} p_j(1-p_j) & i = j \\ -p_j p_i & i \ne j \end{cases}$$

The top case is a score's effect on its own weight; the bottom case is its effect on a competitor's, negative because the weights share a fixed total of 1.

Try it with two scores. If they are equal, $p = [0.5, 0.5]$ and the diagonal entry is $0.5 \times 0.5 = 0.25$. If they differ by 11, $p \approx [0.99998, 0.00002]$ and the same entry is about $0.00002$, over ten thousand times smaller.

The general case works the same way. If $p_j$ is near 1 or near 0, then $p_j(1-p_j) \approx 0$. Each off-diagonal entry $-p_jp_i$ is also near 0, because at most one weight can be near 1, so at least one factor is tiny. Every entry of the Jacobian is tiny, so almost no gradient flows back through the softmax — and since $W_Q$ and $W_K$ are *upstream* of it, they receive almost no learning signal. The attention pattern freezes at whatever the initialisation happened to produce.

**The fix.** Divide the scores by $\sqrt{d_k}$ before the softmax. Dividing a random variable by $c$ divides its variance by $c^2$, so

$$\mathrm{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1$$

Unit variance, whatever the head dimension. That is the whole point: the scaling exists so that head dimension can be changed without changing how peaked the attention distribution starts out.

> **Answer (why $\sqrt{d_k}$ and not $d_k$):** Because it is the *standard deviation* that grows like $\sqrt{d_k}$, not the variance. Dividing by $d_k$ would over-correct and shrink the logits toward zero as heads got wider, giving a distribution too flat to distinguish anything. You divide by the scale of the quantity, and the scale of a random sum is its standard deviation.

The one-sentence version, which is what to say out loud: *scores are a sum of $d_k$ products so their standard deviation grows like $\sqrt{d_k}$; without the scaling the softmax saturates as heads get wider, and a saturated softmax has near-zero gradient.*

## The causal mask

![Three panels. Left: the lower-triangular causal mask. Middle: the resulting attention weights. Right: row sums of the attention weights, at 1.0 when masking before the softmax and far below 1.0 for early positions when masking after.](/courses/ai-lab-interviews/attn-causal-mask.svg)

Set every position where the key index exceeds the query index to $-\infty$ **before** the softmax:

```python
mask = torch.ones(S, S, dtype=torch.bool).tril()
scores = scores.masked_fill(~mask, float("-inf"))
probs = scores.softmax(dim=-1)
```

**Pitfall (masking after the softmax):** Zeroing probabilities after the softmax would leave the remaining rows unnormalized — they would no longer sum to 1, and the output would be a shrunken convex combination whose scale depends on position. Masking before means the softmax normalizes over exactly the allowed set.

**Gotcha (why $-\infty$ and not a large negative number):** In fp32 and bf16 a sentinel like `-1e9` actually does give exactly zero probability after the max subtraction — bf16 shares fp32's exponent range, so it is comfortably representable. The real hazards are: **fp16**, whose maximum is 65504, so `-1e9` becomes `-inf` on the cast anyway or overflows unpredictably; and any pipeline that *adds* a second bias or mask afterwards, which can pull a finite sentinel back into a range where it contributes. `float("-inf")` is unambiguous under all three. The one wrinkle: a row that is entirely masked yields `nan`, which is why implementations that pad on the left need care.

## MHA, MQA, GQA

**Key idea:** The problem GQA solves is not compute, it is *memory bandwidth during decoding*. At every generated token, the model reads the entire KV cache from HBM. Decoding is memory-bound, not compute-bound, so the size of the cache directly sets the token rate.

| Variant | KV heads | Cache size | Quality |
|---|---|---|---|
| MHA | $H$ | $1\times$ | baseline |
| MQA | 1 | $1/H$ | measurable degradation, training instability reported |
| GQA | $G$, typically 4–8 | $G/H$ | essentially baseline |

GQA partitions the $H$ query heads into $G$ groups, each sharing one K head and one V head. Llama 2 70B uses 64 query heads and 8 KV heads — an 8x cache reduction. In code, the only change is a `repeat_interleave` (or an expanded view) of K and V before the score matmul.

**The interview follow-up:** "Why not just use MQA if the cache is the problem?" Because collapsing to a single KV head loses too much representational diversity and destabilizes training at scale; GQA was introduced precisely as the interpolation that keeps almost all the quality with almost all the savings.

# Positional Information

You should be able to list all four families and give a trade-off for each.

## 1. Sinusoidal absolute (2017)

Fixed sines and cosines at geometrically spaced frequencies, added to the embedding. No parameters, and in principle extrapolates. In practice models do not learn to use it beyond the training length.

## 2. Learned absolute (GPT-2, BERT)

A trainable table of shape $(S_{max}, d)$, added to the embedding. Simple and effective — and hard-capped at $S_{max}$. There is no defined behavior past the end of the table, which is the reason GPT-2 cannot exceed 1024 tokens.

## 3. Relative bias (T5, ALiBi)

Add a bias to the attention scores that depends on the distance $i - j$. T5 learns a bucketed bias; ALiBi uses a fixed linear penalty $-m \cdot |i-j|$ with a per-head slope $m$. ALiBi extrapolates remarkably well and costs nothing to compute, but it bakes in a strong recency prior.

## 4. Rotary (RoPE) — the current default

![Three panels. Left: cosine of the rotation angle against token position for five channel pairs, showing wavelengths from 6 to nearly 20000 tokens. Middle: wavelength against channel pair index on a log scale, a straight line. Right: the dot product of a rotated query and key against relative offset, with three different absolute base positions falling exactly on top of one another.](/courses/ai-lab-interviews/rope-frequencies.svg)

Rather than adding anything, RoPE **rotates** Q and K by an angle proportional to position. Take one head's query vector, of length $d_h$, and split it into pairs of numbers: `q[0:2]`, `q[2:4]`, and so on. Treat each pair as an arrow on a flat page and turn it. A token at position $m$ has pair $i$ turned by the angle $m\theta_i$, in radians, where $\theta_i$ is that pair's turn per token. Here $i$ counts pairs from 0 to $d_h/2 - 1$; it is not a token position. Early pairs turn quickly and later pairs slowly, like the hands of a clock.

For the pair of channels $(2i, 2i+1)$ at position $m$:

$$\theta_i = \frac{1}{10000^{2i/d_h}}, \qquad \begin{pmatrix} q'_{2i} \\ q'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix} q_{2i} \\ q_{2i+1}\end{pmatrix}$$

The $2 \times 2$ matrix is just the standard "turn this arrow" operation. In Python, for one pair with `a = m * theta`, it is `(q0*cos(a) - q1*sin(a), q0*sin(a) + q1*cos(a))`.

> **Worked example (only the gap matters):** Let one pair have $\theta = 0.1$, and let the unrotated query and key pairs both be $(1, 0)$. Put the query at position 7 and the key at position 5. They turn by 0.7 and 0.5 radians, so the angle between them is 0.2 and their dot product is $\cos(0.2) \approx 0.98$. Move them to positions 107 and 105: both turn much further, but the angle between them is still 0.2 and the score is still 0.98.

**Key idea (why RoPE is relative):** A dot product depends on the angle between two arrows, not on where both are pointing. Turning the query by $m\theta_i$ and the key by $n\theta_i$ changes the angle between them by $(m-n)\theta_i$. So, for given query and key contents, $q_m' \cdot k_n'$ depends on position only through the *relative* offset $m-n$. Absolute position enters the computation, but only relative position survives into the attention scores.

**Why this is better in practice:**

- Relative by construction, with no extra parameters and no addition to the residual stream.
- Applied to Q and K only, never to V — position should affect *which* tokens you attend to, not *what* is retrieved from them.
- Extends cleanly: rescaling the base (NTK-aware scaling) or the position index (linear interpolation) buys longer context with modest continued pretraining. This is how nearly every long-context extension in the wild is done, and it is a very common follow-up question.

**Gotcha (the two RoPE conventions):** the "interleaved" convention pairs channels $(0,1), (2,3), \dots$ — this is what Meta's reference `llama/model.py` does, via complex arithmetic over adjacent pairs. The "split-half" convention pairs $i$ with $i + d_h/2$, and is what HuggingFace `transformers` and GPT-NeoX use, which is precisely why the HF conversion script permutes the Q and K weights. Both are valid rotations, but a checkpoint trained with one and served with the other produces fluent-sounding garbage. This is a real production bug and an excellent thing to mention.

# Normalization

## LayerNorm

$$\mathrm{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\odot\gamma + \beta$$

normalizing over the feature dimension, per token. Note this is per-token — unlike BatchNorm, it has no dependence on other examples, which is what makes it usable with variable batch sizes and during autoregressive decoding.

## RMSNorm

$$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}\odot\gamma$$

Drops the mean subtraction and the bias. The empirical finding is that re-centering contributes essentially nothing — the benefit is re-scaling — so you save a reduction pass and $d$ parameters per norm. At scale that is a real fraction of the memory-bandwidth cost of a layer.

**Pitfall (the implementation detail interviewers probe):** compute the norm in float32 even when the model runs in bf16. Summing squares of bf16 values across thousands of channels loses far too much precision. Every serious implementation upcasts inside the norm and downcasts on the way out.

## Pre-norm versus post-norm

**Post-norm** (2017): `x = Norm(x + Sublayer(x))`. Every residual passes through a normalization, so the gradient path from the loss to layer 1 is squeezed at every step. Deep post-norm stacks need careful learning-rate warmup and still diverge.

**Pre-norm** (everything modern): `x = x + Sublayer(Norm(x))`. The residual stream is a clean additive highway from input to output; gradients reach early layers undiminished. Pre-norm models train stably at 100+ layers.

**Pitfall (the final norm):** The cost of pre-norm is that the residual stream's magnitude grows with depth, which is why a final norm before the output head is mandatory in pre-norm architectures — forget it and the logits are badly scaled. Omitting the final norm is one of the classic seeded bugs in a debug-the-transformer interview.

# The Feed-Forward Network

Standard: $\mathrm{FFN}(x) = W_2\,\mathrm{ReLU}(W_1x)$ with hidden size $4d$, giving $8d^2$ parameters.

SwiGLU: $\mathrm{FFN}(x) = W_3(\mathrm{Swish}(W_1x)\odot W_2x)$ with hidden size $\tfrac{8}{3}d$, giving $3 \cdot d \cdot \tfrac{8}{3}d = 8d^2$ parameters — deliberately the same.

The FFN is where most of a transformer's parameters live, and there is good evidence it is where most factual knowledge is stored. It is also the component MoE replaces: swap one FFN for $N$ experts plus a router, activate the top-$k$, and parameters grow while per-token FLOPs do not.

# Parameter Accounting

Per layer, no biases:

- Attention: $4d^2$ — that is $W_Q, W_K, W_V, W_O$. With GQA, $W_K$ and $W_V$ shrink by $G/H$.
- FFN: $8d^2$
- **Total: $12d^2$ per layer**

Plus embeddings: $Vd$, and the output head, another $Vd$ unless tied.

$$N \approx 12Ld^2 + Vd$$

![Two panels. Left: stacked parameter counts for GPT-2 small, GPT-2 XL, Llama-2 7B and Llama-2 70B, split into attention, FFN and embeddings. Right: embeddings as a percentage of total parameters, 31% for GPT-2 small falling to under 1% for Llama-2 70B.](/courses/ai-lab-interviews/params-breakdown.svg)

> **Worked example (Llama-2-7B):** $L=32$, $d=4096$, $V=32000$.
>
> $12 \times 32 \times 4096^2 = 6.44$B, plus $32000 \times 4096 = 0.13$B embeddings. About 6.6B, against a real count of 6.74B. The 0.16B gap is almost entirely the **untied output head** — Llama-2 does not tie, so it pays $Vd$ twice (0.13B) — plus the rounded SwiGLU hidden size of 11008 rather than 10923 (0.03B). Note 7B uses full MHA (32 query heads, 32 KV heads); GQA appears only in the 34B and 70B, and it would *reduce* the count, not raise it. Being able to do this estimate live, out loud, and land within 5% is a strong signal.

# After 2023: The Deltas Interviewers Now Expect

The Llama-style stack above is still the reference answer, but several post-2023 changes have become standard interview material in their own right. Know them at one level of depth: what each one is, what it replaces, and why.

## Multi-head Latent Attention (MLA)

GQA shrinks the KV cache by *sharing* heads. MLA — introduced in DeepSeek-V2 and carried through V3 and R1 — shrinks it by **low-rank compression** instead: project each token's K and V into a single shared latent vector, cache only that latent plus a small "decoupled" RoPE key, and reconstruct per-head K and V with up-projections. Two details make it work, and both are good interview material:

- **The up-projections never run at inference.** Because attention is bilinear, the K up-projection can be absorbed into $W_Q$ and the V up-projection into $W_O$, so attention operates against the cached latent directly and full-size K and V are never materialized.
- **RoPE has to be decoupled.** A position-dependent rotation sitting between the latent and the up-projection would break that absorption trick, so MLA carries position in a small separate rotary key shared across heads.

![Two side-by-side flows. Left, as written: the cached latent c_t (512 + 64 per token per layer) is up-projected to a per-head key k = W_UK c_t every step, then scored as q transpose k. Right, as served: the per-head key is never formed and the score is computed directly as h transpose (W_Q transpose W_UK) c_t, with the bracketed matrix folded into W_Q offline; the 64 rotary dimensions stay outside the fold.](/courses/ai-lab-interviews/mla-absorption.svg)

The numbers, per token per layer for DeepSeek-V3: a 512-dim latent plus a 64-dim RoPE key = 576 cached elements, versus $2 \times 8 \times 128 = 2048$ for a GQA model with 8 KV heads at head dim 128, and $2 \times 128 \times 128 = 32{,}768$ for its 128 query heads under full MHA. Unlike MQA and GQA, which buy cache with a little quality, DeepSeek reports MLA at or above MHA quality. "GQA versus MLA" is now a standard follow-up to any KV-cache discussion.

![Two panels. Left: cached elements per token per layer on a log scale, 32768 for MHA, 2048 for GQA-8, 256 for MQA and 576 for MLA. Right: total KV cache at batch 32 against context length for the four schemes, with a dashed line at the aggregate memory of an eight-GPU H100 node.](/courses/ai-lab-interviews/kv-cache-schemes.svg)

## QK-norm

Apply an RMSNorm to the queries and keys (over the head dimension) after projection, before RoPE and the score matmul. It bounds the attention logits, which shuts off a specific large-scale failure: logits grow during training, softmax saturates, and the loss spikes. Introduced for ViT-22B, now standard in Gemma 3, Qwen3, and OLMo 2. If asked what to do about attention-logit blowups, QK-norm is the current answer; Gemma 2's logit soft-capping was the interim one.

## Hybrid local/global attention

Rather than every layer paying full-context attention, current models interleave **sliding-window layers** with occasional full-attention layers — Gemma 3 runs five local layers (1024-token window) per global layer; GPT-OSS alternates a 128-token window with full attention. Only the global layers keep a full-length KV cache, so long-context memory drops severalfold with little quality cost. This is often paired with **attention sinks**: models dump surplus attention mass on the first tokens, so those are kept permanently attendable (or replaced by a learned per-head sink logit, as in GPT-OSS) — evict them from the cache and quality collapses.

![Four panels. The first three show which keys a query may attend to: a full causal triangle, a narrow sliding-window band, and the same band with the first two columns kept attendable as sinks. The fourth plots KV cache per sequence against context length, with an all-global stack rising steeply and a five-local-to-one-global stack rising far more slowly.](/courses/ai-lab-interviews/attention-patterns.svg)

## Long context by default

The train-at-4k-then-extend era is over. Current models pretrain with a much larger RoPE base — Llama 3 uses 500,000 — and add a staged long-context phase, shipping 128k+ natively. Interpolation, NTK-aware base scaling, and YaRN remain the right answer for stretching an *existing* checkpoint, but "how do labs get long context" is now answered with base scaling plus long-context training, not post-hoc tricks alone.

# Weight Tying

Share the embedding matrix with the output projection: $W_{out} = W_{emb}^{\top}$. Saves $Vd$ parameters.

- At $d=768, V=50257$: 38M of a 124M-parameter model. Enormous.
- At $d=8192, V=128000$: 1B of a 70B model. Marginal.

So it matters most at small scale, which is why GPT-2 ties and several large modern models do not. The backward-pass subtlety is worth mentioning: a tied matrix receives gradient from *both* the embedding lookup and the output projection, and those gradients sum. That is the branch-sum rule biting in a real architecture.
