# Solution Walkthrough

## `epsilon_schedule`

```python
frac = min(1.0, (episode - 1) / (EPS_DECAY_UNTIL - 1))
return EPS_START + frac * (EPS_END - EPS_START)
```

Episode 1 → exactly 1.0, episode 300 → exactly 0.05, clamped after. Any monotone decay with roughly this range trains fine; the checks only care that learning happens, so an off-by-one here won't fail you — but the exact endpoints make the epsilon curve in the Lab tab land where the text says it will.

## `epsilon_greedy_action`

```python
if rng.random() < epsilon:
    return int(rng.integers(4))
return int(np.argmax(Q[s]))
```

The only difference from the bandit version is `Q[s]` — the estimates are now indexed by where you're standing. Everything you knew about the selector still holds.

## `q_learning_update`

```python
target = r if done else r + GAMMA * float(np.max(Q[s2]))
Q[s, a] += alpha * (target - Q[s, a])
```

Two lines carrying the whole module:

- `np.max(Q[s2])` — the **next** state's best value, which makes it a one-step lookahead; and *max* rather than the action actually taken next, which makes it **off-policy** (module 7 is entirely about this distinction).
- `r if done` — the terminal mask. The unit check feeds a terminal transition whose `s2` row is full of juicy values and asserts you ignored them.

## Why the training checks pass with room

Reference numbers: first-50 mean return −139.6, last-50 mean +5.0 (check: gap > 20 — actual gap ≈ 145), eval success 99% (check ≥ 85%), eval mean return +6.4 (check > 0). The slack is deliberate: a correct implementation with, say, a slightly different clamp in the schedule shifts the rng stream and lands on different exact numbers, but nowhere near the thresholds.

## Two experiments worth running

1. **Kill exploration**: set `EPS_START = 0.05`. The agent exploits an all-zero table, ties break toward action 0 (up), and it grinds against the top wall for 150 steps an episode. The return curve is a flat line at the floor — burn that picture in; "my agent found a corner and stayed there" is the most common real-world RL failure report.
2. **Optimistic initialization**: change the table init to `np.full((n_states, 4), 10.0)` and set `EPS_START = 0.0`. Watch the agent explore *systematically with zero randomness* — every unvisited cell looks like a promised +10 until tried. Optimism as an exploration strategy, UCB's cousin, in one changed line.
