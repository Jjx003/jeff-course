# Solution Walkthrough

## `update_estimate`

```python
counts[arm] += 1
estimates[arm] += (reward - estimates[arm]) / counts[arm]
```

Bump first, divide by the new count. Unrolling three pulls of 1, 2, 6: estimates go 1 → 1.5 → 3, which is the running mean at every step. The recursion is exact, not approximate: it's just the algebraic rearrangement of $\frac{1}{n}\sum r_i$.

The shape to burn in is `estimate += step_size * (target - estimate)`. Q-learning is this line with `target = r + γ max Q[s']`. SARSA is this line with `target = r + γ Q[s', a']`. The bandit version is the base case of the whole family.

## `select_epsilon_greedy`

```python
if rng.random() < EPSILON:
    return int(rng.integers(ARMS))
return int(np.argmax(estimates))
```

Note that the random branch can land on the greedy arm too — that's correct and standard; "explore" means "ignore the estimates," not "avoid the best arm."

## `select_ucb`

```python
untried = np.flatnonzero(counts == 0)
if untried.size:
    return int(untried[0])
bonus = UCB_C * np.sqrt(np.log(t) / counts)
return int(np.argmax(estimates + bonus))
```

The untried-arm guard is not a technicality: the formula divides by `counts`, and more importantly an arm with zero data has *infinite* uncertainty, which "pull it once" implements exactly.

## Why the checks are shaped this way

- The exact `1e-12` check on the incremental mean catches every off-by-one variant of the update, which numerical thresholds on the training run would let slide through.
- The regret comparison (UCB < epsilon-greedy at 2000 steps) is robust to any correct implementation because both agents run on the same seeded reward stream — the gap in the reference run is nearly 2:1.
- The "best-arm share above 0.65" bound is loose on purpose: epsilon-greedy's asymptotic share is $1 - \varepsilon\frac{K-1}{K} = 0.91$, and the reference run reaches 0.90, but the early exploration phase drags the average.

## What to notice in the Lab tab

The bars for arms 3-ish and worse never converge to their ticks — epsilon-greedy pulls them a handful of times, decides "bad," and the estimate stays wherever those few samples left it. That is not a bug. It is the efficiency of the algorithm: *the point of exploration is to earn the right to stop caring about most of the world.* You only need estimates to be accurate enough to rank the top, not accurate everywhere.
