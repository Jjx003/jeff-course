# Figure attribution

Every image in this directory is an **original computed figure** generated for
this course by `tools/course-figures/reinforcement_learning_figures.py`. None
is a reproduction, trace, or redraw of a figure from any paper or book.

Three figures deliberately *recreate famous published experiments* — they re-run
the experiment with this course's own code and fixed seeds, rather than
reproducing the original artwork:

- `06-td-vs-mc.svg` re-runs the 5-state random-walk TD-vs-MC comparison from
  Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.),
  example 6.2.
- `07-cliff-online.svg` re-runs the cliff-walk online-return experiment from
  the same book's example 6.6, using the course lab's environment.
- `14-beta-sweep.svg` reproduces the *shape* of the reward-overoptimization
  trade-off studied at scale in Gao, Schulman & Hilton (2022), "Scaling Laws
  for Reward Model Overoptimization," by sweeping the KL coefficient of the
  module 14 lab's own training loop.

Sutton & Barto's book and the papers this course cites are not licensed for
figure redistribution (or their licensing is unclear), so where a module wants
a specific published figure, it links to the source instead. See the sibling
tracks' ATTRIBUTION files for the same policy.

## How to regenerate

```bash
uv run tools/course-figures/reinforcement_learning_figures.py
```

Set `FIG_PREVIEW_DIR` to also emit PNGs somewhere scratch, which makes layout
problems easier to spot than in SVG.

## What each figure computes

| File | Module | What is plotted |
|---|---|---|
| `01-discount-horizons.svg` | 01 | Closed-form discount weights $\gamma^k$ and cumulative weight fraction for $\gamma \in \{0.9, 0.95, 0.99\}$, with effective horizons $1/(1-\gamma)$ marked. |
| `02-regret-shapes.svg` | 02 | Mean cumulative regret and best-arm pull share over 400 simulated ten-armed Gaussian bandits per agent: $\varepsilon$-greedy (0.1, 0.01) vs UCB ($c=2$), 3000 steps. |
| `04-value-wave.svg` | 04 | State values of the module 4 lab's exact 7×7 world after 1, 2, 4, 8, 16 sweeps of value iteration and at convergence ($\gamma = 0.97$, slip 0.15). |
| `04-slip-policies.svg` | 04 | The same world solved to convergence at slip 0, 0.15, and 0.3, with greedy-policy arrows, showing risk-shaped routing emerge from the expectation. |
| `06-td-vs-mc.svg` | 06 | RMS value error vs episodes on the 5-state random walk: TD(0) at $\alpha \in \{0.05, 0.1, 0.15\}$ vs constant-$\alpha$ MC at $\{0.01, 0.02, 0.03\}$, 400 runs per curve. |
| `07-cliff-online.svg` | 07 | Smoothed online return per episode on the cliff walk for Q-learning vs SARSA ($\varepsilon = 0.1$ fixed, $\alpha = 0.5$), averaged over 60 trainings each. |
| `09-pg-update.svg` | 09 | Closed-form anatomy of one softmax policy-gradient step: the distribution, the zero-sum score $\mathbf{1}_a - \pi$, and the post-update distributions for either advantage sign. |
| `09-baseline-variance.svg` | 09 | Standard deviation of the gradient estimate vs batch size, with and without a batch-mean baseline, on a two-action policy with all-positive rewards; 6000 batches per point. |
| `12-kl-tilt.svg` | 12, 14 | The closed-form optimum $\pi^* \propto \pi_{ref} \cdot e^{r/\beta}$ on a 12-token toy reference, at $\beta \in \{\infty, 1, 0.25, 0.05\}$, with a degenerate high-reward token highlighted. |
| `14-beta-sweep.svg` | 14 | Final proxy reward, true quality, and distinct-sample fraction after running the module 14 lab's REINFORCE fine-tuning at eight KL strengths $\beta$, 150 iterations each, evaluated on 64 samples. |
| `01-mdp-graph.svg` | 01 | An original three-state "espresso robot" MDP drawn as a state/action graph; the caption's $V^*$ and $Q$ values are computed by value iteration inside the script. |
| `02-arm-overlap.svg` | 02 | The module 2 lab's exact ten arm-reward densities (means drawn from its seed), with the single-pull best-vs-runner-up win probability computed in closed form. |
| `06-visitation-trails.svg` | 06 | Log state-visitation counts for episodes 1–50 vs 451–500 of the module 6 lab's exact Q-learning training run. |
| `07-cliff-spaghetti.svg` | 07 | Sixty late-training epsilon-greedy episode trajectories per agent on the cliff walk, drawn as jittered translucent trails, with mid-episode cliff falls marked. |
| `10-phase-portrait.svg` | 10 | Pole angle vs angular velocity: the trained linear-softmax policy's decision regions (policy trained by the script with the module 10 loop), untrained episodes, and trained-policy recoveries from three out-of-distribution shoves. |
| `12-rlhf-pipeline.svg` | 12 | An original block-diagram of the three-stage RLHF pipeline with the KL leash and the RL loop marked; no numbers, structure only. |
| `13-bigram-matrices.svg` | 13 | Row-normalized next-letter probability tables for three bigram policies: count-pretrained reference, module 13's REINFORCE-from-scratch training, and module 14's hacked proxy fine-tune — all trained inside the script with the labs' code. |
| `04-bellman-backup.svg` | 04 | An original block diagram of one Bellman backup for the cell directly right of the pit; every probability, reward and value in it was read off the module 4 lab's own solution at convergence (28 sweeps). |
| `07-three-backups.svg` | 07 | An original block diagram comparing the value-iteration, Q-learning and SARSA backups as one pipeline with two knobs; structure only. |
| `10-reinforce-loop.svg` | 10 | An original block diagram of one REINFORCE iteration on the module 10 lab's 2 × 4 policy; structure only, with the lab's batch size and stopping threshold. |
| `13-token-mdp.svg` | 13 | An original block diagram of one eight-letter generation drawn as an episode, followed by the scoring and update steps of the module 13 lab; structure only. |
| `16-dqn.svg` | 16 | An original block diagram of DQN as module 6's loop with experience replay and a target network marked; structure only. |
| `17-grpo.svg` | 17 | An original block diagram of GRPO-style RL with verifiable rewards and a group-relative baseline; structure only. |
