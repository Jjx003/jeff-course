# Solution Walkthrough

## `sample_sequence`

```python
ctx = 0
seq = []
for _ in range(LENGTH):
    p = softmax(logits[ctx])
    a = int(rng.choice(V, p=p))
    seq.append(a)
    ctx = a + 1
return seq
```

Eight lines that are, structurally, `model.generate(max_new_tokens=8)`: condition on context, softmax, sample, append, re-condition. The `+1` offset encodes "row 0 is BOS"; every autoregressive stack has this same bookkeeping hidden in its position handling.

## `reinforce_step`

```python
rewards = np.asarray(rewards, dtype=float)
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
grad = np.zeros_like(logits)
for seq, adv in zip(batch, advantages):
    ctx = 0
    for a in seq:
        p = softmax(logits[ctx])
        row = -p
        row[a] += 1.0
        grad[ctx] += row * adv
        ctx = a + 1
logits += LR * grad / len(batch)
```

Three things to see in it:

1. **It is GRPO's advantage computation.** Sequence-level rewards, group-mean baseline, whitening by the group std, advantage broadcast to every token, score-function gradient. What full GRPO adds is PPO machinery around it: a clipped probability ratio so a batch can be reused for several updates, a per-response average over tokens, and a KL-to-reference term in the loss.
2. **The gradient accumulates before applying.** One `logits +=` per batch, divided by batch size. Applying `LR * grad` per sequence without the division makes updates 32× too big and collapses the policy onto `wallllll` by about iteration 25; the unit check `the batch gradient is computed first, then applied once` exists because both training checks would still pass.
3. **The context walk is re-done here**, independent of sampling. The `(ctx, a)` pairs must reproduce the sampled chain; a divergence between the two walks (the `+1` again) trains rows that never made the decisions.

## The reference trajectory

Untrained mean reward 0.158 → 0.697 at iteration 200; final 64-sample mean 0.680; best final samples `stherthe`, `sthesthe` (0.89–0.91). The check thresholds (double the untrained mean, clear 0.45) sit far below all of that: across eight seeds the reference's final mean ranged from 0.62 to 0.80, so any correct implementation passes regardless of rng-stream details.

The curve's shape is the flywheel from theory: flat near 0.15 for about 40 iterations, a slow drift to about 0.22 by iteration 80, then a steady climb as BOS→`s` and `s`→`t` catch, followed by `t`→`h` and `h`→`e`. In the sample feed the ignition is legible letter by letter: `s…` pins around iteration 50, `st…` from 80, `sth…` from 120.

## Where the ceiling is, and why we stop before it

Left running, this policy converges to one string — `stherere`, reward 1.000 with ITERS=400, the reward's exact argmax — mode collapse complete. The lab stops at 200 iterations to hand you a model that is *good and still diverse*, because diversity is the resource module 14 spends. If you ran the ITERS=400 experiment: that repeated string is what "fully optimized" means when nothing anchors the distribution. Hold the image; the next module is about the anchor.
