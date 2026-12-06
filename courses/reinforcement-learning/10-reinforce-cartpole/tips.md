# Debugging Guide

**`returns-to-go discounts correctly: False`.** You walked forward, or applied $\gamma$ to the current reward. The recursion is backward: start at the last step, carry $G \leftarrow$ `rewards[t]` $+ \gamma G$. The last entry must equal the last reward exactly.

**Return curve sinks from ~20 to ~10 and stays there for 150 iterations.** The gradient is misdirected:

1. Signs flipped in the score — `p - onehot` instead of `onehot - p` trains the pole to fall as fast as possible (the curve pins near 9, which is at least funny).
2. Every step scaled by the same number — using `adv[0]` for everything multiplies the whole batch's score sum by one arbitrary constant, which carries no information; the curve drifts down to ~10.

**Two variants that look wrong but are not this bug.** Using one whitened scalar per episode (its total return) for every one of its steps is module 9's whole-episode estimator: unbiased, noisier, and on this task only a little slower (74–80 iterations across three seeds, against 58–74 for the reference). And the outer product transposed, `np.outer(obs, grad_logits)`, is 4×2: numpy refuses to `+=` it into a 2×4 array, but if you "fix" that with `.reshape(2, 4)` the entries are silently scrambled. Check `grad.shape == W.shape` and never reshape a gradient to make it fit.

**Curve wobbles between ~55 and ~150 for dozens of iterations, or collapses to ~10-step episodes and stays there.** You centered the returns but did not divide by the std. Unwhitened advantages grow with episode length, so the effective step size swells just as the policy starts succeeding. On the reference seed this variant hovers for about 80 iterations, reaches 475 at iteration 84, and then its greedy policy averages only 315 steps, failing the `400+` check; on some other seeds it collapses and never recovers. Per-episode whitening is *not* this bug: it passes, just more slowly (see Theory).

**An advantage index that is off by one has no visible symptom.** The index `i` must advance once per *step* across the whole batch, in the same order the returns were concatenated. But shifting every advantage by one step still solves (57–109 iterations across three seeds), because neighbouring steps have nearly identical returns-to-go, and none of the checks notice. Catch it by asserting `i == len(adv)` after the loop and by comparing `policy_gradient` against a hand-computed gradient on a two-step batch.

**Everything passes but the playground pole drifts off the track slowly.** Not a bug. The greedy policy balances the pole but may not center the cart — position costs nothing in the reward. Look at your learned $W$: the $x$ column is small compared to $\theta$'s. The reward you wrote is the behaviour you got, a tiny preview of module 14.

# Reading the Lab Tab Like an Exam

1. The curve's noise *before* the breakout: measure roughly how much two adjacent iterations can differ. Now explain why a batch of 8 short episodes has that much variance in its mean.
2. Watch the iteration-10 recorded episode. The failure is almost always the same direction. What asymmetry in the current weights causes a consistent failure side?
3. In the playground, nudge the pole hard twice in the same direction quickly. Where does recovery happen — cart acceleration or position? Connect it to which observation column carries the biggest weight.

# What to Say in an Interview

> "REINFORCE with returns-to-go and a whitened batch baseline. The gradient per step is (onehot − p) outer obs, scaled by the advantage. It's unbiased up to a small O(1/batch) term, because the batch mean includes each step's own return, but high-variance. The baseline is nearly free variance reduction since the score function has zero mean. On CartPole a linear softmax policy is sufficient because the task is linearly controllable, so it isolates the estimator from representation issues."

Then, unprompted: "whiten the rewards within a group of samples for the same prompt instead of within a batch of episodes, and that's GRPO's advantage; GRPO then wraps it in PPO's clipped ratio and a KL penalty" — that sentence is current and lands.

# Further Reading

- Karpathy (2016), "Deep Reinforcement Learning: Pong from Pixels" (blog post) — the canonical readable REINFORCE walkthrough; this lab is its 8-parameter cousin.
- Schulman et al. (2016), "High-Dimensional Continuous Control Using GAE" — what advantages become when you get serious about them.
