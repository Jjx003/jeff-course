# Debugging Guide

**`returns-to-go discounts correctly: False`.** You walked forward, or applied $\gamma$ to the current reward. The recursion is backward: start at the last step, carry $G \leftarrow r_t + \gamma G$. The last entry must equal the last reward exactly.

**Return curve is a flat line at ~20 for 150 iterations.** The gradient is zero-ish or misdirected:

1. Signs flipped in the score — `p - onehot` instead of `onehot - p` trains the pole to fall as fast as possible (curve pins near 9, which is at least funny).
2. The advantage isn't attached per step — using one scalar (e.g. the episode's total) for every step of every episode still trains, but 3–5× slower; using `adv[0]` for everything trains never.
3. The outer product transposed: `np.outer(obs, grad_logits)` is 4×2 and numpy will broadcast-mangle it into garbage without erroring if you then `+=` into a 2×4 with reshape. Check `grad.shape == W.shape` explicitly.

**Curve climbs to ~150 then collapses to 20 repeatedly.** Whitening is missing or per-episode. Raw advantages grow with episode length, the effective step size explodes just as the policy starts succeeding, and each success bombs the weights. The sawtooth is the signature.

**Curve reaches ~350 but never 475.** Usually a subtle indexing slip: the advantage index `i` must advance once per *step* across the whole batch, in the same order the returns were concatenated. Off-by-one desynchronizes advantages from steps and caps performance.

**Everything passes but the playground pole drifts off the track slowly.** Not a bug. The greedy policy balances the pole but may not center the cart — position costs nothing in the reward. Look at your learned $W$: the $x$ column is small compared to $\theta$'s. The reward you wrote is the behaviour you got, a tiny preview of module 14.

# Reading the Lab Tab Like an Exam

1. The curve's noise *before* the breakout: measure roughly how much two adjacent iterations can differ. Now explain why a batch of 8 short episodes has that much variance in its mean.
2. Watch the iteration-10 recorded episode. The failure is almost always the same direction. What asymmetry in the current weights causes a consistent failure side?
3. In the playground, nudge the pole hard twice in the same direction quickly. Where does recovery happen — cart acceleration or position? Connect it to which observation column carries the biggest weight.

# What to Say in an Interview

> "REINFORCE with returns-to-go and a whitened batch baseline. The gradient per step is (onehot − p) outer obs, scaled by the advantage. It's unbiased but high-variance — the baseline is free variance reduction since the score function has zero mean. On CartPole a linear softmax policy is sufficient because the task is linearly controllable, so it isolates the estimator from representation issues."

Then, unprompted: "the same estimator with a group-mean baseline is essentially GRPO" — that sentence is current and lands.

# Further Reading

- Karpathy, "Deep RL from Pixels" (Pong from pixels blog post) — the canonical readable REINFORCE walkthrough; this lab is its 8-parameter cousin.
- Schulman et al. (2016), "High-Dimensional Continuous Control Using GAE" — what advantages become when you get serious about them.
