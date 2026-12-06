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

Reference numbers: first-50 mean return −139.6, last-50 mean +5.0 (check: gap > 20 — actual gap ≈ 145), eval success 99% (check ≥ 85%), eval mean return +6.4 (check > 0). The slack is deliberate, because a correct implementation with, say, a slightly different clamp in the schedule shifts the rng stream and lands on different exact numbers. Measured variants: an `episode / 300` schedule gives 92% success, random tie-breaking in the argmax 91%, an exponential decay 86%. That last one shows the slack is not unlimited — and across 40 different seeds the reference itself falls short of the 85% or return-above-0 bar on 6. If your unit checks pass and a training check fails narrowly, check that your random calls match the docstrings before hunting for a logic bug.

## Two experiments worth running

1. **Kill exploration**: set `EPS_START = 0.05` — or `EPS_START = EPS_END = 0.0` for a purely greedy agent. You might expect an agent that exploits an all-zero table to find a corner and stay there. It doesn't: every check still passes, with 100% evaluation success, and the first 50 episodes average −70 instead of the reference's −140. The reason is the reward structure. Every step costs −1, so each action the agent tries drops below 0 while untried actions still read 0 — the zero table is *optimistic*, and greedy behaviour becomes "try whatever I haven't tried yet". That is systematic exploration with no randomness at all. It works only because the step cost pushes every tried action below the untried ones long before any news from the goal arrives; in a world where early actions earn small positive rewards, the tried actions would look *better* than 0 and a greedy agent would have no reason to leave them.
2. **Optimistic initialization, on purpose**: change the table init to `np.full((n_states, 4), 10.0)` and set `EPS_START = 0.0`. Now the optimism is explicit — every unvisited action looks like a promised +10 until tried — and the lab still reaches the goal in 100% of evaluations. Optimism as an exploration strategy, UCB's cousin, in one changed line.
