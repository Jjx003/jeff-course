# REINFORCE on CartPole

The classic control benchmark, solved the policy-gradient way. A cart slides on a track; a pole balances on the cart; you push left or right, +1 per step survived, and the episode ends when the pole passes 12° or the cart leaves the track (500 steps max).

The policy is deliberately tiny: a **2×4 weight matrix**. Logits = $W \cdot [x, \dot{x}, \theta, \dot{\theta}]$, softmax, sample. Eight numbers separate flailing from perfect balance — CartPole is linearly controllable, so all the interesting work is in the *gradient estimate*, not the architecture.

## What to implement

The three clauses of the reading, as code:

1. `policy_probs` — stable softmax of $W \cdot \text{obs}$ (subtract the max logit first).
2. `returns_to_go` — walk the rewards backward: $G_t = r_t + \gamma G_{t+1}$.
3. `policy_gradient` — the full REINFORCE estimator over a batch of 8 episodes: whiten all the returns-to-go into advantages, then accumulate $(\mathbf{1}_a - p)\,\text{obs}^\top \cdot \text{adv}$ per step, averaged over episodes.

The harness trains until the batch mean return hits 475 (early-stopping within 150 iterations) and then evaluates the greedy policy. Reference run: solved in 58 iterations, ~3 seconds, greedy eval a perfect 500.

## Watch it in the Lab tab

- The **batch mean return** curve is your first honest look at policy-gradient noise: it lurches, plateaus around 200, then breaks upward. Compare its texture to Q-learning's curve from module 6 — that difference is the variance the reading kept warning about.
- **Recorded episodes** at iterations 1, 10, and 40: the first is a ~20-step faceplant, the last doesn't end.
- When training finishes, the **playground** goes live: the browser runs the actual cart-pole physics locally with your trained weights driving. Press *Run the trained policy*, then hit the **nudge buttons** to whack the pole and watch the policy catch it. You trained eight numbers; go shove them.

## Rules of engagement

This is the hardest lab so far, and the one closest to an ML-coding interview screen: "implement REINFORCE" is a real prompt at real labs. Give yourself 40 minutes with autocomplete off before consulting tips. The two failure modes that eat the most time are silent shape bugs in the outer product and forgetting that whitening happens over the *whole batch's* concatenated steps, not per-episode.
