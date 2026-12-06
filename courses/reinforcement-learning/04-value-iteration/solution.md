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

Three loops, no cleverness — 49 states × 4 actions × 3 outcomes is 588 multiply-adds per call. The only trap is the placement of the mask: it must zero the *future* term, not the reward. Falling into the pit still pays its −26; what it doesn't pay is $\gamma V(\text{pit})$. In this world $V(\text{pit})$ happens to stay 0 throughout planning, so the mask never changes the sweeps' answer — which is why the harness's first check tests `q_from_v` on its own, with 100 planted on the goal cell: the cell below the goal, moving up, must come out at exactly $0.85 \times 29 + 0.075 \times (-1) + 0.075 \times (-1) = 24.5$.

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

The reference run converges in 28 sweeps (fast — terminal states cap how far value has to travel, so the $\gamma$-contraction bound is very pessimistic here), gets $V(\text{start}) = 5.714$, and reaches the goal in 89% of 200 slippery evaluation episodes. Your code draws no random numbers, so any correct implementation produces the same greedy policy and exactly these numbers; the 80% bar is there to reject policies that are broken, not to absorb luck. The checks split the common bugs between them:

- a missing mask fails only the mask check (the sweeps still give 5.714);
- a missing reward term leaves every value at 0.000, below the 2-to-10 band, and fails the mask check and both evaluation checks;
- using only the intended move and ignoring the slip outcomes gives 11.254 — the no-slip world's value — above the band, and fails the mask check.

The printed `V(start)` line is compared to three decimals, so a Gauss–Seidel (in-place) sweep, which stops at 5.715, differs from the expected output even though its own checks pass.

## The experiment worth running

After the checks pass, change one line in `make_env` — `slip=0.0` — and Run again, then try `slip=0.3`. Watch the cell directly below the pit, (3,5): with no slip it points right, along the pit's edge, because walking the edge is free; with slip it bends down and around. The cells at (2,4) and (2,6) point straight past the pit at every setting and pay for it in value instead. The prediction Answer on the main page has every number. You will never again confuse "the environment is risky" with "the agent was told to be careful"; the caution lives entirely in the expectation, and it changes an arrow only where a safer route exists.
