# Solution Walkthrough

## `sarsa_update`

```python
target = r if done else r + GAMMA * float(Q[s2, a2])
Q[s, a] += alpha * (target - Q[s, a])
```

Next to the provided Q-learning update the diff is literally `np.max(Q[s2])` → `Q[s2, a2]`. Everything the experiment shows follows from that substitution.

## Why the harness carries `a` the way it does

```python
a = epsilon_greedy_action(Q, s, EPSILON, rng)     # once, before the loop
for ...:
    s2, r, done = env.step(a, rng)
    a2 = epsilon_greedy_action(Q, s2, EPSILON, rng)
    sarsa_update(Q, s, a, r, s2, a2, done, ALPHA)
    s, a = s2, a2                                  # a2 is then TAKEN
```

The action in the target and the action taken next are the same draw. Drawing a fresh action for the update and another for behaviour looks harmless and is a different algorithm: its target has the same average as SARSA's, so the online returns hardly change, but learning and acting come apart, and on some seeds the final greedy policy never reaches the goal. Theory's section on the quintuple has the ten-seed numbers.

## The reference numbers

With $\alpha = 0.5$, $\varepsilon = 0.1$, 800 episodes each: Q-learning's greedy route is the optimal 13 steps (return −13); SARSA's greedy route detours (return −17, 17 steps, up to the top row, along it, and back down); online return over the last 100 episodes averages −40.5 for Q-learning versus −22.5 for SARSA. The −40 is the arithmetic from theory.md showing up on schedule: mostly −13ish episodes, salted with epsilon-caused −100s.

## The prediction question, resolved

Drop `EPSILON` to 0.01 and rerun: Q-learning's route is unchanged at 13 steps (it was already learning the greedy answer), while **SARSA's route slides down toward the edge**, from the top-row detour to row 1, and stops there. The problem page's Answer has the arithmetic and the seed-by-seed routes. Note that `SARSA earns more while learning` prints `False` at this setting (online −17.0 for SARSA against −14.9 for Q-learning): with falls ten times rarer, the edge route's tax almost vanishes. At $\varepsilon \to 0$ the SARSA target's $a'$ is almost always the argmax, and the two updates converge to the same algorithm. If you predicted "SARSA changes," you understood the module; most first guesses are "Q-learning gets safer," which has it exactly backwards.

## Why we still teach both in 2026

The split runs straight through modern RL: everything with a replay buffer is Q-learning's lineage (off-policy is what makes old data legal), and every policy-gradient method including the PPO inside RLHF pipelines is SARSA's lineage (you must evaluate the policy you're actually running — which is why those pipelines collect a fresh batch of rollouts, reuse it for only a few epochs of clipped updates, and then discard it instead of hoarding it).
