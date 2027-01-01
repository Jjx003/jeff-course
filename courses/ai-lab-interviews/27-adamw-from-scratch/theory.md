# The Step, Line by Line

For one parameter tensor `p` with gradient `g`:

```python
state["t"] += 1
t = state["t"]

m.mul_(beta1).add_(g, alpha=1 - beta1)
v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

m_hat = m / (1 - beta1 ** t)
v_hat = v / (1 - beta2 ** t)

p.add_(p, alpha=-lr * weight_decay)
p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
```

PyTorch methods ending in `_` change a tensor in place:

| Code | Meaning |
|---|---|
| `m.mul_(b).add_(g, alpha=a)` | $m\leftarrow bm+ag$ |
| `v.addcmul_(g, g, value=a)` | $v\leftarrow v+a\,g\cdot g$, elementwise |
| `p.addcdiv_(x, y, value=-lr)` | $p\leftarrow p-\eta\,x/y$, elementwise |

In-place changes matter for `m` and `v`: the next call must find the updated values in `self.state[p]`.

**Increase `t` first.** At $t=0$, $1-\beta^0=0$ and the correction divides by zero.

**Square each element.** For $g=[3,4]$, `g * g` is $[9,16]$. A dot product would give the single number 25 and lose the separate scales.

**Key idea:** Decay changes `p`, not `g`. It is therefore never divided by $\sqrt{\hat v}$. This is the difference between AdamW and Adam with L2 regularization.

**Decay uses the old weight.** It comes before the gradient step, as in PyTorch. Reversing the two lines changes the result slightly.

**Gotcha:** Add `eps` *after* the square root: $\sqrt{\hat v}+\epsilon$. This is Adam's definition. Normalization layers do the opposite and use $\sqrt{\text{mean square}+\epsilon}$. They are different formulas for different operations.

Wrap `step` in `@torch.no_grad()`, as the starter does. Updating weights is not part of the model's calculation, so autograd should not record it.

## The step-one identity

> **Derivation (the step-one identity):** Both averages start at zero. For a nonzero gradient $g$ at $t=1$:
>
> $$\hat{m}_1 = \frac{(1-\beta_1)g}{1-\beta_1} = g, \qquad \hat{v}_1 = \frac{(1-\beta_2)g^2}{1-\beta_2} = g^2$$
>
> With $\epsilon=0$, the update is $-\eta\,g/|g|$. Its size is $\eta$, and its sign is opposite to the gradient.

This applies to each parameter, not to the length of the whole update. A parameter with zero gradient does not move. With $\epsilon=10^{-8}$, the size is very slightly below $\eta$ for ordinary gradients.

Without correction, the first step is

$$\eta\frac{(1-\beta_1)|g|}{\sqrt{(1-\beta_2)g^2}} = \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}}$$

With this exercise's betas, 0.9 and 0.95, that is $0.1/0.2236=0.447$ of the correct step. With $\beta_2=0.999$, it is 3.16 times the correct step.

## The schedule

With a peak of 0.01, 100 warmup steps, 1000 total steps and a floor of 10%:

| Step | Calculation | Rate |
|---|---|---|
| 50 | $0.01\times50/100$ | 0.005 |
| 100 | end of warmup | 0.01 |
| 550 | halfway through decay: $0.01(0.1+0.9\times0.5)$ | 0.0055 |
| 1200 | past the end | 0.001 |

```python
if step < warmup:
    return peak * step / warmup
progress = min(1.0, (step - warmup) / (total - warmup))
return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))
```

- `progress` goes from 0 to 1, so the cosine goes from 1 to −1 and the factor `0.5 * (1 + cos)` from 1 to 0.
- `min` keeps it at 1 after the end. Otherwise the cosine, and the learning rate, would rise again.
- `min_frac` is a fraction of the peak, not a learning rate.
- Step 0 has rate 0, so an update there changes nothing. Some training loops use `step + 1` for this reason; this exercise expects 0.

## Global versus per-tensor clipping

```python
total = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
if total > max_norm:
    for g in grads:
        g.mul_(max_norm / (total + 1e-6))
```

Let tensor A hold the single gradient 3 and tensor B the single gradient 4, with a limit of 1:

| Method | A | B | Ratio A:B |
|---|---|---|---|
| Before | 3 | 4 | 3:4 |
| Global: divide both by 5 | 0.6 | 0.8 | 3:4 |
| Per tensor | 1 | 1 | 1:1 |

Global clipping keeps the direction of the whole gradient. Per-tensor clipping can turn it.

Each *individual* tensor keeps its direction in both methods, because each is multiplied by one positive number. The script's per-tensor direction check therefore cannot detect this mistake on its own. The global-norm check does: several tensors clipped separately to length 1 have a combined length above 1.

The `1e-6` follows PyTorch's convention and leaves the clipped norm just below the limit. Return `total`, the norm before clipping; it is useful to log.
