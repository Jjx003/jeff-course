# REINFORCE on CartPole

The classic control benchmark, solved the policy-gradient way. A cart slides on a track; a pole balances on the cart; you push left or right, +1 per step survived, and the episode ends when the pole passes 12° or the cart leaves the track (500 steps max).

The policy is deliberately tiny: a **2×4 weight matrix**. Logits = $W \cdot [x, \dot{x}, \theta, \dot{\theta}]$, softmax, sample. Eight numbers separate flailing from perfect balance — CartPole is linearly controllable, so all the interesting work is in the *gradient estimate*, not the architecture.

By the end you will have trained a policy that balances the pole for the full 500 steps using nothing but the log-derivative trick from module 9 — no value table, no model, no differentiating the physics.

Here is one training iteration end to end. Everything in it is from the reading; the diagram just puts the pieces in the order the code runs them.

![A loop of six boxes. Top row, left to right: the policy W, a two-by-four weight matrix; roll out eight episodes recording every state, action and reward; returns-to-go, walking the rewards backward. Down the right side into the bottom row, right to left: advantages, whitened as G minus the batch mean over the standard deviation; score times advantage, the softmax score one-hot minus p times the observation transposed, times A; gradient ascent, W plus-equals the learning rate times the batch average, which feeds back to the policy.](/courses/reinforcement-learning/10-reinforce-loop.svg)

The advantages box is module 9's **whitening**: subtract the batch mean of the returns-to-go (the baseline, so an action is pushed up only if its return beat the batch average) and divide by their batch standard deviation (so the step size stays comparable as episodes grow from 20 steps to 500; module 9 quoted this run's numbers). Here the $\gamma = 0.99$ discount also caps any single $G_t$ just under 100, even in a 500-step episode. On this lab's fixed seed, dropping both operations still passes, but dropping only the division does not (the Debugging tab shows what that run looks like). What the full recipe buys is a run that works across seeds.

## What to implement

The three clauses of the reading, as code:

1. `policy_probs` — stable softmax of $W \cdot \text{obs}$ (subtract the max logit first).
2. `returns_to_go` — walk the rewards backward: $G_t = r_{t+1} + \gamma G_{t+1}$, where $r_{t+1}$ is `rewards[t]`, the reward that followed action $a_t$ (module 1's convention; the starter's docstring writes the same recursion with the code's 0-based index, `r_t`).
3. `policy_gradient` — the full REINFORCE estimator over a batch of 8 episodes: whiten all the returns-to-go into advantages, then accumulate $(\mathbf{1}_a - p)\,\text{obs}^\top \cdot \text{adv}$ per step, averaged over episodes.

The harness trains until the batch mean return hits 475 (early-stopping within 150 iterations) and then evaluates the greedy policy. Reference run: solved in 58 iterations, ~3 seconds, greedy eval a perfect 500.

## Watch it in the Lab tab

- The **batch mean return** curve is your first honest look at policy-gradient noise: it lurches, plateaus around 200, then breaks upward. Compare its texture to Q-learning's curve from module 6 — that difference is the variance the reading kept warning about.
- **Recorded episodes** at iterations 1, 10, and 40 are *greedy* runs (argmax action, no sampling), so they flatter the policy: in the reference run they last 134, 357 and the full 500 steps, while the sampled batches at those iterations averaged only 22, 70 and 360. The gap between the two is how much of the stochastic policy's failure is exploration noise rather than a bad decision rule.
- When training finishes, the **playground** goes live: the browser runs the actual cart-pole physics locally with your trained weights driving. Press *Run the trained policy*, then hit the **nudge buttons** to whack the pole and watch the policy catch it. You trained eight numbers; go shove them.

## Rules of engagement

This is the hardest lab so far, and the one closest to an ML-coding interview screen: "implement REINFORCE" is a real prompt at real labs. Give yourself 40 minutes with autocomplete off before consulting tips. The failure mode that eats the most time is a silent shape bug in the outer product. Also whiten over the *whole batch's* concatenated steps, not per episode: per-episode whitening still passes, but it throws away the between-episode comparison and learns more slowly (Theory has the numbers).
