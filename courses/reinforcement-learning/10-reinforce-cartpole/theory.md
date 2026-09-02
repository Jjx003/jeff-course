# Deeper: This Lab's Machinery

## Why a linear policy suffices

Near upright, the cart-pole's dynamics linearize, and control theory says a linear state-feedback controller stabilizes it. A linear-softmax policy contains every such controller (steeply, as the weights grow). So the *representation* is never the bottleneck in this lab — if training fails, the estimator or its variance is at fault, never "the model was too small." That's a diagnostic luxury deliberately chosen; enjoy it once, because deep RL never grants it again.

Which also explains the endgame: as $W$ grows in magnitude, the softmax saturates toward deterministic, exploration dies out naturally, and the batch mean glides to 500 without an epsilon schedule in sight. Policy-gradient methods anneal their own exploration through the entropy of the policy — one of their quiet elegances (and, at scale, a failure mode called premature entropy collapse; PPO adds an entropy bonus for exactly that reason).

![Phase portrait of the pole in angle versus angular-velocity space. The background is split by a dashed diagonal decision boundary into a region where the trained policy pushes left and one where it pushes right. Gray trajectories from an untrained random policy wander out to red walls at plus and minus 12 degrees. Three green trajectories, started from hard shoves well outside the training distribution, zigzag in a fine sawtooth back into a tight band around the upright center.](/courses/reinforcement-learning/10-phase-portrait.svg)

The portrait above (trained with this lab's exact loop) shows *what* those eight numbers learned. Two things to find in it: the decision boundary is a **diagonal** — the policy reads $\dot{\theta}$ and intervenes while the angle still looks innocent, which is the entire skill of pole balancing — and the green recoveries are **sawtooth**, not smooth, because a bang-bang controller flips its full force across the boundary many times a second. That chattering line is what a "balanced" pole actually is.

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

The lab concatenates every step's $G_t$ from all 8 episodes and whitens the whole vector. Whitening per-episode would erase exactly the signal you need: a 15-step episode's steps would be scored only against each other, hiding the fact that the *entire episode* was bad compared to the 80-step one next to it. Cross-episode whitening lets long episodes dominate positively — which, when reward is +1/step, is precisely the learning signal.

Also note the units. Raw $G_t$ in a solved run reaches ~99 (the $\gamma^k$ sum caps at $1/(1-\gamma) = 100$); early runs top out at ~18. Without normalization, the same learning rate would mean utterly different step sizes at the start and end of training. After whitening, "advantage 1.0" always means "one σ better than this batch's typical" — the learning rate finally means one thing.

## Why $\gamma = 0.99$ and not 1.0

With undiscounted returns every prefix of a long episode has nearly the same $G_t$, so all actions in it get nearly the same score — credit assignment washes out and variance climbs with the horizon. $\gamma = 0.99$ gives a ~100-step effective window: long enough to feel the pole's slow dynamics, short enough that an action is mostly judged by its own consequences. In the balanced endgame it hardly matters (every action is good); it earns its keep in the messy middle of training.

## The sampling line, examined

```python
action = int(rng.random() < p[1])
```

One uniform draw against the probability of "push right" — a two-outcome categorical sample. The greedy flag swaps in argmax for evaluation and playback. Worth noticing what does *not* happen: no epsilon anywhere. The stochastic policy IS the exploration; sampling from it and following its own gradient is the entire on-policy loop. (Which also means this data is single-use: after one update the policy changed, and the old episodes describe the wrong policy — the reading's on-policy tax, paid in wall-clock.)

## From here to PPO in two sentences

Collect a batch under $\pi_{old}$, but take *several* gradient steps on it, correcting each with the ratio $\pi_\theta / \pi_{old}$ and clipping the ratio so no step trusts stale data too far — that's PPO. Everything else in its paper is the same estimator you just built: returns, baseline (a learned one), whitened advantages, softmax scores.
