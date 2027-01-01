# AdamW From Memory

```python
@torch.no_grad()
def step(self):
    for group in self.param_groups:
        lr, (b1, b2) = group["lr"], group["betas"]
        eps, wd = group["eps"], group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if not state:
                state["t"] = 0
                state["m"] = torch.zeros_like(p)
                state["v"] = torch.zeros_like(p)

            state["t"] += 1
            t, m, v = state["t"], state["m"], state["v"]
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)

            p.mul_(1 - lr * wd)                              # weight decay
            p.addcdiv_(m_hat, v_hat.sqrt() + eps, value=-lr)  # gradient step
```

Check three things: `t` is 1 on the first update, decay changes `p` rather than `g`, and `v` averages the **elementwise square**.

# Rapid-Fire Answers

**"Why bias correction?"**
> `m` and `v` start at zero, so early averages are too small. Dividing by `1 - beta^t` removes the effect of the start. Without it, the first step is about 3.2 times too large with betas 0.9 and 0.999, but less than half the right size with 0.9 and 0.95.

**"Why warmup?"**
> Early averages contain only a few batches. Adam normalizes each gradient, so even noisy directions get a step of about the learning rate. Warmup keeps the combined movement small while the averages and activations settle.

**"Adam versus AdamW?"**
> Adam with L2 adds `lambda * theta` to the gradient, so decay is divided by `sqrt(v)` too, and weights with large gradients decay less. AdamW shrinks the weight directly, so decay does not depend on gradient size.

**"Why warmup-stable-decay over cosine?"**
> Cosine needs the run length in advance. WSD holds the peak rate and decays only when I want a finished model, so I can branch from a stable checkpoint. The main gain is flexibility, not a guaranteed lower loss.

**"Loss spiked at step 40k. What do you do?"**
> I compare the timing of the loss, gradient norm and learning rate, then rerun the saved batch on a checkpoint from before the spike. That separates bad data from damaged weights. If one update caused it, I return to a checkpoint before that update, skip the batch and consider a tighter clip or lower rate. I would also check attention-score growth.

**"How do you pick a learning rate for a model 10x larger?"**
> First I ask what grew. If it is only width, ten times the parameters is about 3.2 times the width. With μP and Adam, hidden-matrix rates fall by that factor, and a rate tuned on a small model transfers. Without μP I would use that as a starting guess. Either way I run a short sweep, because depth, batch size and training length can also change the best rate.

# Traps

- **Describing AdamW only as "moving the decay".** Say why: decay no longer depends on gradient size.
- **Applying decay to norms and biases by accident.** The common convention is matrices only.
- **Starting bias correction at `t = 0`.** The denominator is zero.
- **Saying uncorrected Adam always starts too large.** It depends on both betas.
- **Treating linear or square-root scaling as a law.** They are starting points with assumptions.
- **Saying clipping preserves the AdamW update direction.** It preserves the gradient direction.
- **Rolling back to a checkpoint after the bad update.** Its weights are already affected.

# Further Reading

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): the AdamW paper.
- [Tensor Programs V](https://arxiv.org/abs/2203.03466): μP and tuning on small models.
- [MiniCPM](https://arxiv.org/abs/2404.06395): warmup-stable-decay in practice.
- [Muon](https://kellerjordan.github.io/posts/muon/): the original explanation.
- [PaLM](https://arxiv.org/abs/2204.02311): section 5.1 discusses loss spikes in a large run.
