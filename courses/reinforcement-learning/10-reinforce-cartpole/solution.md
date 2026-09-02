# Solution Walkthrough

## `policy_probs`

```python
logits = W @ obs
z = logits - logits.max()
e = np.exp(z)
return e / e.sum()
```

The max-subtraction looks paranoid for two logits — until the endgame, when the trained weights push logit gaps past 40 and naive `exp` starts flirting with overflow. Stability habits are free; keep them unconditional.

## `returns_to_go`

```python
G = np.zeros(len(rewards))
running = 0.0
for t in range(len(rewards) - 1, -1, -1):
    running = rewards[t] + GAMMA * running
    G[t] = running
return G
```

Backward, one multiply-add per step. The forward version is quadratic and — worse — invariably introduces an off-by-one in the discount power.

## `policy_gradient`

```python
all_G = np.concatenate([returns_to_go([r for _, _, r in ep]) for ep in episodes])
adv = (all_G - all_G.mean()) / (all_G.std() + 1e-8)

grad = np.zeros_like(W)
i = 0
for ep in episodes:
    for obs, action, _ in ep:
        p = policy_probs(W, obs)
        grad_logits = -p
        grad_logits[action] += 1.0
        grad += np.outer(grad_logits, obs) * adv[i]
        i += 1
return grad / len(episodes)
```

The three load-bearing choices, in order of how often they're gotten wrong:

1. **One flat advantage vector, indexed in step order.** The concatenation order and the double-loop order must agree; the shared counter `i` is the simplest way to make that impossible to desynchronize.
2. **Whitening over the whole batch** — episodes are scored against each other, which is where most of the signal lives when reward is +1/step.
3. **`(onehot − p)` built by mutation** (`-p` then `+= 1`) rather than allocating a one-hot — cheap, and it reads as the math.

Dividing by `len(episodes)` (not total steps) keeps long episodes proportionally influential — a batch's worth of gradient, not a step's.

## The reference run

Solved (batch mean ≥ 475) at iteration 58; greedy evaluation 500.0 across all 20 episodes. The curve's shape is canonical REINFORCE: noisy crawl to ~200, a break upward once the policy survives long enough to *generate data about the good regime*, then a fast glide as softmax saturation kills off exploration by itself. That data-flywheel shape — better policy → better data → better gradient — is the third hard thing from module 1, finally working *for* you instead of against you.

## Experiments worth running

1. **Remove whitening** (use raw `all_G - mean`): watch the sawtooth collapse pattern from the debugging guide happen on schedule.
2. **`GAMMA = 1.0`**: still solves, noticeably later — flat credit assignment across each episode.
3. **`BATCH = 1`**: pure single-episode REINFORCE. It *does* eventually solve; watching how drunk the curve is on the way makes the case for batching better than any paragraph.
