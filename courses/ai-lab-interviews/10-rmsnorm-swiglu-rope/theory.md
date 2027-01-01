# RMSNorm

## What a normalisation layer is doing there at all

Activations flowing through a deep stack have no reason to stay a sensible size. Each block adds its output into the residual stream, so magnitudes accumulate; a layer that has learned large weights hands the next layer large inputs, and a hundred layers later the numbers are either enormous or vanishing. Either way training falls over — softmaxes saturate, gradients vanish, and in low precision the values simply stop being representable.

A normalisation layer fixes that by force. Before each sub-layer, rescale the vector at every position to a standard size, then let a learned gain $\gamma$ decide how big it should actually be. The network keeps control of scale, but as an explicit learned parameter rather than as an accident of a hundred multiplications.

LayerNorm, the 2017 choice, did two things: subtract the mean (**re-centering**) and divide by the standard deviation (**re-scaling**). RMSNorm keeps only the second.

## RMSNorm by hand

Take one token with two features, `x = [1, 7]`:

1. **Square:** `[1, 49]`.
2. **Mean:** `(1 + 49) / 2 = 25`.
3. **Root:** `sqrt(25) = 5`. This is the vector's typical size, its *root mean square*.
4. **Divide:** `[1/5, 7/5] = [0.2, 1.4]`.
5. **Apply the learned gain**, one number per feature. With gain `[1, 2]`, the result is `[0.2, 2.8]`.

Dividing by a positive number never flips a sign: `[-1, 7]` would give `[-0.2, 1.4]`. LayerNorm can flip one, because it first subtracts the mean. On `[1, 7]` the mean is 4 and the standard deviation is 3, so it gives `[-1, 1]` before its gain and bias.

In code, the mean runs over the **last** axis, so every token gets its own size: `(B, S, d)` becomes `(B, S, 1)`. The `keepdim=True` keeps that final 1, which lets the result broadcast against `x`.

The formula is the same five steps, plus a tiny $\epsilon$ for safety:

$$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}\odot\gamma$$

Here $d$ is the number of features and $\gamma$ is the gain, `self.weight` in the code. The $\epsilon$ stops a division by zero, and $\odot$ is elementwise multiplication, one learned gain per feature.

Compared to LayerNorm: no mean subtraction, no bias. The empirical finding is that re-centering does not contribute; re-scaling is what stabilizes training. You save one reduction pass and $d$ parameters per norm.

## The fp32 detail

```python
def forward(self, x):
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    return (x.to(dtype)) * self.weight
```

Three things are deliberate here.

**The upcast.** Summing $d$ squared bf16 values accumulates error fast — bf16 has 8 bits of mantissa. Every production implementation computes the statistic in fp32.

**Where the downcast happens.** After the normalization, before the weight multiply. `self.weight` is a parameter in the model dtype; multiplying in fp32 and casting afterwards would give a slightly different result and, more importantly, a different gradient dtype path.

**`rsqrt` rather than dividing by `sqrt`.** One instruction instead of two, and it is the form every kernel uses. Small, but it is the sort of thing that signals you have read real code.

## Where epsilon goes

**Pitfall:** $\epsilon$ goes inside the square root, added to the mean square. Adding it outside — to the square root's result — changes the behavior for small-magnitude inputs and is a real bug in a few implementations in the wild.

# SwiGLU

## The gate by hand

SwiGLU makes two projections of the same token. One carries content; the other, the gate, decides how much of each feature gets through.

The gate goes through Swish, which PyTorch calls `F.silu`: `swish(z) = z * sigmoid(z)`. Large positive inputs pass almost unchanged, and large negative ones go close to 0. Suppose the hidden size is 2 and the projections have produced:

```text
gate projection   [ 2.00, -2.00]
after swish       [ 1.76, -0.24]
up projection     [ 3.00,  3.00]
multiply          [ 5.28, -0.72]
```

Both features carried the same content, 3. The gate amplified the first and mostly suppressed the second. Note that it is not a 0-to-1 switch: it can exceed 1 or be slightly negative.

The code then projects back to `d`. Shapes go `(B, S, d)` to two tensors of `(B, S, d_ff)`, which multiply entry by entry (`*`, not `@`), and then back to `(B, S, d)`:

```python
self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

In notation, with $\odot$ for that elementwise multiply:

$$\mathrm{SwiGLU}(x) = W_{down}\big(\mathrm{Swish}(W_{gate}\,x) \odot W_{up}\,x\big)$$

## Where 8d/3 comes from

Count weights for `d = 64`. The old ReLU FFN has two matrices, `64 -> 256` and `256 -> 64`, so `2 * 64 * 256 = 32,768` weights. SwiGLU has three matrices, each with `64 * d_ff` weights. Spending the same budget means `d_ff = 32,768 / (3 * 64) = 170.67`. The script rounds down to 170, giving 32,640 weights, about 0.4% fewer.

For any `d`, the ReLU FFN has $2 \cdot d \cdot 4d = 8d^2$ weights, so:

$$3 \cdot d \cdot d_{ff} = 8d^2 \implies d_{ff} = \frac{8}{3}d$$

In practice implementations round $\tfrac{8}{3}d$ up to a multiple of 256 for kernel efficiency. Llama-2-7B has $d = 4096$, so $\tfrac{8}{3}d = 10922$, rounded to **11008** — a number worth recognizing, because it appears in every Llama config and looks arbitrary until you know where it comes from.

**Gotcha (naming, since it trips people up):** The *gate* is the branch that goes through Swish. The *up* projection is the linear branch. They are multiplied elementwise, then the *down* projection returns to $d$. Some codebases name them `w1, w2, w3` in a different order than you expect — always check which one gets the activation.

# RoPE

## One pair by hand

RoPE treats two neighbouring numbers as an arrow on a flat page and turns that arrow by an angle that grows with the token's position.

Take the pair `(1, 0)`, an arrow pointing right, and turn it by 90 degrees, where `cos = 0` and `sin = 1`:

```text
new even = 1 * cos - 0 * sin = 0
new odd  = 1 * sin + 0 * cos = 1
```

The result is `(0, 1)`, pointing up: a **counter-clockwise** turn with the length still 1. The minus sign belongs to the first line only.

**Why this encodes distance.** Pretend each position adds 30 degrees, and let both `q` and `k` start as `(1, 0)`:

| `q` position | `k` position | `q` angle | `k` angle | Gap | Dot product |
|---|---|---|---|---|---|
| 2 | 1 | 60° | 30° | 30° | 0.866 |
| 5 | 4 | 150° | 120° | 30° | 0.866 |
| 5 | 2 | 150° | 60° | 90° | 0 |

Moving both tokens by 3 changes nothing. Changing the gap changes the score.

**Direction counts too.** With `q = (1, 0)` and `k = (0, 1)`, the score is `+0.5` when `q` is one position after `k`, and `-0.5` when it is one before. "Relative" means the signed offset, not just the distance.

## The construction

A head has `dh` numbers, so it has `dh / 2` pairs, and each pair turns at its own speed. For `dh = 4` there are two pairs:

| Pair | Channels | Turn per position | Angle at position 3 |
|---|---|---|---|
| 0 | 0, 1 | 1 radian | 3 radians |
| 1 | 2, 3 | 0.01 radian | 0.03 radians |

The last column is row 3 of `freqs` in the code below: rows are positions, columns are pairs. PyTorch's `cos` and `sin` expect radians (1 radian is about 57 degrees).

In general, for pair $i$ at position $m$, rotate by angle $m\theta_i$ where

$$\theta_i = \mathrm{base}^{-2i/d_h}, \qquad \mathrm{base} = 10000$$

Check it on pair 1 above: $10000^{-2/4} = 1/100 = 0.01$. In code, `torch.arange(0, head_dim, 2)` produces `0, 2, 4, ...`, which is already $2i$, so do not double it again.

Low-index pairs rotate fast (short wavelength, local structure); high-index pairs rotate slowly (long wavelength, global position). It is the same geometric frequency ladder as sinusoidal encoding, applied as a rotation rather than an addition.

![Three panels. Left: cosine of the rotation angle against token position for five channel pairs. Middle: wavelength against channel pair index. Right: the rotated dot product against relative offset for three absolute base positions, all coinciding.](/courses/ai-lab-interviews/rope-frequencies.svg)

## Why relativity falls out

The table above showed this with numbers; here is the general version. Write $R_m$ for "turn by position $m$'s angles". Transposing a rotation undoes it, so $R_m^{\top}R_n$ means "turn forward by $n$, then back by $m$", a net turn of $n - m$. Here $q$ and $k$ are column vectors, so $q^{\top}k$ is the ordinary dot product.

> **Derivation:** A rotation matrix $R_m$ is orthogonal, and $R_m^{\top}R_n = R_{n-m}$. So
>
> $$(R_m q)^{\top}(R_n k) = q^{\top}R_m^{\top}R_n k = q^{\top}R_{n-m}k$$
>
> The script labels the offset $m - n$ instead. That is the same information with the sign reversed.
>
> Absolute position enters the computation; only the difference survives into the score. That single line is the best possible answer to "how does RoPE work" and takes fifteen seconds to say.

## Implementation

```python
# cache, built once
inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2) / head_dim))
freqs = torch.outer(torch.arange(seq_len), inv_freq)   # (S, dh/2)
cos, sin = freqs.cos(), freqs.sin()

# applied per forward
x1, x2 = x[..., 0::2], x[..., 1::2]        # interleaved convention
out_even = x1 * cos - x2 * sin
out_odd  = x1 * sin + x2 * cos
```

Here `x1` holds the first number of every pair and `x2` the second, each `(B, H, S, dh/2)`. The `(S, dh/2)` tables broadcast over batch and heads. In `apply_rope`, slice them to `offset:offset + S` first, then write the outputs back into channels `0::2` and `1::2` so each pair stays in place. Concatenating them instead would change the channel order.

Details that matter:

- **Q and K only, never V.** Position should determine *which* tokens you attend to, not *what* is retrieved from them. Rotating V is a real bug people ship.
- **After the head split.** Rotation is per head, over the head dimension.
- **Cache the tables.** Recomputing sin and cos every forward pass is pure waste; every implementation precomputes to `max_seq_len`.
- **The two conventions.** *Interleaved* pairs channels $(0,1), (2,3), \dots$; *split-half* pairs $i$ with $i + d_h/2$. Both are valid rotations and both train fine. Mixing them between training and serving produces a model that emits fluent nonsense — a genuinely famous class of production bug.

## Extending context

Because RoPE is a function of position rather than a lookup table, you can change that function after training:

- **Position interpolation.** Divide positions by a factor $s$ so a model trained to 4k covers $4ks$ tokens. Cheap, needs a little continued pretraining, degrades short-context quality slightly.
- **NTK-aware scaling.** Increase the base instead, which stretches low-frequency (long-wavelength) components more than high-frequency ones. Better short-context preservation.
- **YaRN.** Combines the two with per-frequency treatment and an attention temperature correction. The most refined of the extension family.

**Key idea:** "How would you extend a 4k model to 32k?" is a very common technical-discussion question. Naming these three, and saying that the fundamental limit is that the model never saw genuinely long-range dependencies during training, is the answer. Worth adding: current models mostly sidestep the problem by pretraining with a much larger base in the first place — Llama 3 uses 500,000 rather than 10,000 — plus a staged long-context training phase, so the extension tricks are now mainly for stretching an existing checkpoint.
