# Solution Walkthrough

## `q_from_v`

```python
Q = np.zeros((env.n_states, env.n_actions))
for s in range(env.n_states):
    for a in range(env.n_actions):
        total = 0.0
        for p, s2, r, done in env.transitions(s, a):
            total += p * (r + (0.0 if done else GAMMA * V[s2]))
        Q[s, a] = total
    return Q
```

Three loops, no cleverness — 49 states × 4 actions × 3 outcomes is 588 multiply-adds per call. The only trap is the placement of the mask: it must zero the *future* term, not the reward. Falling into the pit still pays its −26; what it doesn't pay is $\gamma V(\text{pit})$.

## `sweep`

```python
Q = q_from_v(env, V)
new_V = Q.max(axis=1)
delta = float(np.abs(new_V - V).max())
return new_V, delta
```

Synchronous: the whole new array is computed from the old one. `delta` in the max norm is the honest convergence measure because the contraction property is stated in that norm — mean error can look small while one state is still badly wrong.

## `greedy_policy`

```python
return Q.argmax(axis=1)
```

`axis=1` — one action per state. This one-liner is the bridge between the two halves of RL: values are only ever a means; the argmax is the product.

## Why the eval thresholds are where they are

The reference run converges in 28 sweeps (fast — terminal states cap how far value has to travel, so the $\gamma$-contraction bound is very pessimistic here), gets $V(\text{start}) = 5.71$, and reaches the goal in 89% of 200 slippery evaluation episodes. The 80% bar leaves room for the evaluation episodes' shared rng stream to shift slightly if your (correct) implementation differs in float-irrelevant ways; the 2-to-10 band on $V(\text{start})$ would still catch a missing mask (which sends it above 100) or a missing reward term (which sends it far negative).

## The experiment worth running

After the checks pass, change one line in `make_env` — `slip=0.0` — and Run again. The basin around the pit stays (the pit is still bad to *enter*) but the detour vanishes: with no slip, walking the pit's edge is free. Then try `slip=0.3`. You will never again confuse "the environment is risky" with "the agent was told to be careful"; the caution lives entirely in the expectation.
