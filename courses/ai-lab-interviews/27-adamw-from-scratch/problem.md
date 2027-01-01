# AdamW From Scratch

Write the optimizer from module 15, then a learning-rate schedule and gradient clipping. The script compares your optimizer with PyTorch.

## What to implement

1. **`AdamW.step`** updates every parameter that has a gradient. Keep `t`, `m` and `v` in `self.state[p]`. `m` and `v` have the same shape as `p`. Read `lr`, `betas`, `eps` and `weight_decay` from each parameter group.
2. **`lr_at_step`** returns one number: linear warmup, cosine decay, then a constant floor of `peak * min_frac`.
3. **`clip_grad_norm`** calculates one norm across all gradients. If it exceeds the limit, it scales them all in place by the same factor. It returns the norm *before* clipping.

## Check one step by hand

Set $\theta=0$, $g=3$, $\eta=0.01$, betas $(0.9,0.95)$, and no decay or epsilon.

| Quantity | Calculation | Value |
|---|---|---|
| `m` | $0.1\times3$ | 0.3 |
| `v` | $0.05\times9$ | 0.45 |
| `m_hat` | $0.3/0.1$ | 3 |
| `v_hat` | $0.45/0.05$ | 9 |
| new `p` | $0-0.01\times3/\sqrt9$ | −0.01 |

The script runs this case. Without bias correction the step would be $0.01\times0.3/\sqrt{0.45}=0.00447$.

## What the script checks

- **Agreement with `torch.optim.AdamW`** over 25 steps in float64: losses and final parameters must agree within $10^{-10}$.
- **Separate weight decay:** your result must differ from `torch.optim.Adam(weight_decay=...)`, which adds decay to the gradient. The size of the difference is printed to stderr.
- **Bias correction:** with zero epsilon and no decay, a nonzero gradient gives a first step exactly as large as the learning rate.
- **Schedule:** zero at step 0, peak at the end of warmup, never rising afterward, and constant at the floor past the end.
- **Clipping:** the global norm reaches the limit, each tensor keeps its direction, and a small gradient is unchanged.

## The bar

Aim to write `AdamW.step` from an empty file in fifteen minutes. Get it correct first, then practise the time.
