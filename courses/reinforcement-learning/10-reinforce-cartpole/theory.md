# Deeper: This Lab's Machinery

## Why a linear policy suffices

Near upright, the cart-pole's dynamics linearize, and control theory says a linear state-feedback controller stabilizes it. With only two actions (a fixed 10 N push left or right), no policy here can apply a proportional force, but a linear-softmax policy contains the *bang-bang* version of every such controller: push right exactly when a linear function of the state is positive, which is what the softmax approaches as the weights grow. So the *representation* is never the bottleneck in this lab — if training fails, the estimator or its variance is at fault, never "the model was too small." That's a diagnostic luxury deliberately chosen; enjoy it once, because deep RL never grants it again.

Which also explains the endgame. The **entropy of a policy** at a state, $H = -\sum_a \pi(a \mid s) \log \pi(a \mid s)$, measures how spread out its action choice is: $\ln 2 \approx 0.69$ nats for a 50/50 coin, $0$ for a certain action. As $W$ grows, logit gaps widen and entropy falls, so exploration shrinks without an epsilon schedule in sight. In this lab it shrinks only partway. With the reference run's final weights, the sampled policy's preferred action has probability 0.75 on average, and only 7% of steps are above 0.95: near upright $W s \approx 0$, so the policy stays close to a coin flip exactly where either push is harmless. That is enough for the sampled batch to average 500. Policy-gradient methods anneal their own exploration through the policy's entropy — one of their quiet elegances (and, at scale, a failure mode called premature entropy collapse, where entropy falls too far too early; PPO adds an entropy bonus for exactly that reason).

![Phase portrait of the pole in angle versus angular-velocity space. The background is split by a dashed diagonal decision boundary into a region where the trained policy pushes left and one where it pushes right. Gray trajectories from an untrained random policy wander out to red walls at plus and minus 12 degrees. Three green trajectories, started from hard shoves well outside the training distribution, zigzag in a fine sawtooth back into a tight band around the upright center.](/courses/reinforcement-learning/10-phase-portrait.svg)

The portrait above (a policy trained with this lab's algorithm and seed) shows *what* those eight numbers learned. Two things to find in it: the decision boundary is a **diagonal** — the policy reads $\dot{\theta}$ and intervenes while the angle still looks innocent, which is the entire skill of pole balancing — and the green recoveries are **sawtooth**, not smooth, because a bang-bang controller flips its full force across the boundary many times a second. That chattering line is what a "balanced" pole actually is.

## The gradient, dimension by dimension

For one step: probabilities $p \in \mathbb{R}^2$, observation $s \in \mathbb{R}^4$, taken action $a$:

$$
\nabla_W \log \pi(a \mid s) = (\mathbf{1}_a - p)\, s^\top \quad \in \mathbb{R}^{2 \times 4}.
$$

> **Derivation (the softmax score, once and for all):** With logits $z$ and $\pi(a) = e^{z_a} / \sum_k e^{z_k}$,
>
> $$
> \log \pi(a) = z_a - \log \sum_k e^{z_k}
> \;\;\Longrightarrow\;\;
> \frac{\partial \log \pi(a)}{\partial z_j} = \mathbb{1}[j = a] - \frac{e^{z_j}}{\sum_k e^{z_k}} = \mathbb{1}[j=a] - \pi(j).
> $$
>
> The first term is the direct effect of the taken action's own logit; the second is the normalizer pushing back on *every* logit in proportion to its share. Stack over $j$: $\nabla_z \log \pi(a) = \mathbf{1}_a - p$. Then the chain rule through $z = W s$ appends the observation: $\nabla_W = (\mathbf{1}_a - p)\, s^\top$. You will use the $z$-space half again verbatim in module 13, where the "chain rule through the network" step is simply *pick the context's row*.

A rank-one matrix per step: the score direction $(\mathbf{1}_a - p)$ stretched along the observation. Intuition: if you pushed right and things went well, make *states like this one* produce more right-pushes — the outer product is "states like this one" made literal. The advantage scales it; the batch average denoises it.

## Whitening across the batch, not per episode

The lab concatenates every step's $G_t$ from all 8 episodes and whitens the whole vector. Whitening per episode throws away half the signal: a 15-step episode's steps would be scored only against each other, hiding the fact that the *entire episode* was bad compared to the 80-step one next to it. What survives is the within-episode signal (early steps have larger $G_t$ than the steps just before the pole fell, so the last few actions get pushed down), which is still enough to learn from. On the reference seed, per-episode whitening solves CartPole in 81 iterations instead of 58. Cross-episode whitening adds the between-episode comparison and lets long episodes dominate positively — which, when reward is +1/step, is most of the learning signal.

Also note the units. Raw $G_t$ in a solved run reaches ~99 (the $\gamma^k$ sum caps at $1/(1-\gamma) = 100$); a typical 20-step episode at the start tops out at ~18, and the first batch's largest $G_t$ is about 30. Without normalization, the same learning rate would mean utterly different step sizes at the start and end of training. After whitening, "advantage 1.0" always means "one σ better than this batch's typical" — the learning rate finally means one thing.

## Why $\gamma = 0.99$ and not 1.0

With undiscounted returns and +1 per step, $G_t = T - t$: a countdown of the steps left in the episode. Step 0 of a 400-step episode is credited with all 400 later rewards, most of which it had nothing to do with, so its return is dominated by what happened hundreds of steps later — noise from that action's point of view, and the noise grows with the horizon. $\gamma = 0.99$ caps $G_t$ just under 100 and gives a ~100-step effective window: long enough to feel the pole's slow dynamics, short enough that an action is mostly judged by its own consequences. Measured on this lab, $\gamma = 1.0$ still solves, but later: 98 iterations instead of 58 on the reference seed, 84 instead of 65 on another.

## The sampling line, examined

```python
action = int(rng.random() < p[1])
```

One uniform draw against the probability of "push right" — a two-outcome categorical sample. The greedy flag swaps in argmax for evaluation and playback. Worth noticing what does *not* happen: no epsilon anywhere. The stochastic policy IS the exploration; sampling from it and following its own gradient is the entire on-policy loop. (Which also means this data is single-use: after one update the policy changed, and the old episodes describe the wrong policy — the reading's on-policy tax, paid in wall-clock.)

## From here to PPO in two sentences

Collect a batch under $\pi_{old}$, but take *several* gradient steps on it, correcting each with the ratio $\pi_\theta / \pi_{old}$ and clipping the ratio so no step trusts stale data too far — that's PPO. Everything else in its paper is the same estimator you just built: returns, baseline (a learned one), whitened advantages, softmax scores.
