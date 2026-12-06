# Solution Walkthrough

## `policy_probs`

```python
logits = W @ obs
z = logits - logits.max()
e = np.exp(z)
return e / e.sum()
```

The max-subtraction looks paranoid for two logits, and in this lab it is: the trained weights never produce a logit gap above about 5.5, and float64 `exp` only overflows past about 709. It stops being paranoid the moment logits get large — a sharp temperature, a big network's unnormalized outputs — and it costs nothing. Stability habits are free; keep them unconditional.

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

1. **One flat advantage vector, indexed in step order.** The concatenation order and the double-loop order must agree; the shared counter `i` is the simplest way to make that impossible to desynchronize. (A desynchronized index is also invisible in the curve — see the debugging guide — which is why it's worth making impossible rather than detectable.)
2. **Whitening over the whole batch** — episodes are scored against each other, which is where most of the signal lives when reward is +1/step. Per-episode whitening still passes, only more slowly; Theory explains what it loses.
3. **`(onehot − p)` built by mutation** (`-p` then `+= 1`) rather than allocating a one-hot — cheap, and it reads as the math.

Dividing by `len(episodes)` (not total steps) keeps long episodes proportionally influential — a batch's worth of gradient, not a step's. The choice matters more than it looks: dividing by total steps makes each update tens to hundreds of times smaller (8 episodes against 150–4,000 steps), and that variant never reaches 475 within 150 iterations on any of eight seeds, stalling around 30–60.

## The reference run

Solved (batch mean ≥ 475) at iteration 58; greedy evaluation 500.0 across all 20 episodes. The curve's shape is canonical REINFORCE: a noisy climb to about 200 by iteration 30, then a jagged stretch where consecutive batches swing between roughly 160 and 460, and finally a batch of 500 at iteration 58. The climb speeds up once the policy survives long enough to *generate data about the good regime*. The policy never becomes deterministic along the way (its preferred action averages probability 0.75 at the end); it only needs to be decisive away from upright. That data-flywheel shape — better policy → better data → better gradient — is the third hard thing from module 1, finally working *for* you instead of against you.

## Experiments worth running

1. **Remove the std division** (use `all_G - all_G.mean()`): on the reference seed the curve hovers for about 80 iterations, hits 475 on a lucky batch, and the greedy eval then fails the `400+` check; some other seeds collapse to ~10-step episodes. The debugging guide has the exact numbers.
2. **`GAMMA = 1.0`**: still solves, noticeably later (98 iterations instead of 58) — each action is credited with the whole remaining episode.
3. **`BATCH = 1`**: pure single-episode REINFORCE. A single 475-step episode arrives at iteration 65 on the reference seed, but that's one lucky episode, not a solved policy: greedy eval 432 there, and 301 (a failed check) on another seed. Watching how drunk the curve is on the way makes the case for batching better than any paragraph.
