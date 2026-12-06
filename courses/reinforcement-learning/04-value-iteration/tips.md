# Debugging Guide

**`terminal outcomes add no future value (the done mask): False`, and everything else passes.** You dropped the `done` mask in `q_from_v`. This check is the *only* symptom: terminal cells in this world stay at value 0, so without the mask the sweeps still converge to exactly the right numbers (`V(start): 5.714`, 89% success). The check plants 100 on the goal and expects 24.5; a missing mask gives 106.95. The fix is one conditional: future value only flows when `done` is false.

**Every value stays at exactly 0.** `V(start): 0.000`, the greedy policy reaches the goal in 1% of evaluations, and the mask check fails too (it gets 0 instead of 24.5). You forgot the reward term and are backing up only $\gamma V(s')$: starting from zeros, nothing ever becomes nonzero. Check that `r` is inside the sum, weighted by `p`.

**`V(start): 11.254` and the sane-band check fails.** You used only the first outcome of `env.transitions(s, a)` — the intended move — instead of the probability-weighted sum over all three. That solves the world with no slip at all, and 11.254 is exactly the no-slip value of the start. The mask check fails as well (it sees the full +29 instead of 24.5). Evaluation still succeeds in 88% of episodes, so don't expect the policy to look broken.

**`V(start): 5.715` instead of `5.714`, with every check `True`.** Your sweep writes new values into $V$ while still reading from it (Gauss–Seidel style). That is a legitimate variant — it converges in 20 sweeps instead of 28, with `max |ΔV|` still falling smoothly — but it stops at a slightly different point, and the graded output expects the synchronous version: compute the whole new array from the old one, then return it.

**`IndexError: index 42 is out of bounds for axis 0 with size 4`.** Your `greedy_policy` argmax is over the wrong axis. `Q.argmax(axis=1)` gives one action per state (49 of them); `axis=0` gives one state per action (4 of them), and the first greedy rollout crashes when the start cell's index, 42, looks it up.

# Reading the Lab Tab Like an Exam

1. Set the snapshot slider to sweep 3. How far from the goal has any value propagated? Predict the number for sweep 5, then check.
2. If you answered the main page's prediction question, explain the odd arrow below the pit using the slip probability alone, without the Answer's numbers. Then explain why the two cells beside the pit that the route must pass through still point straight past it.
3. Switch the $\max|\Delta V|$ chart to a log scale in your head (or read the numbers off it): does the per-sweep shrink factor stay near $\gamma = 0.97$, or does the decay speed up? What is the board doing when it speeds up?

# What to Say in an Interview

> "Value iteration applies the Bellman optimality backup as an update rule. It converges because the backup is a γ-contraction in max norm — each sweep cuts the worst-case error by at least a factor of γ, from any initialization. In practice the greedy policy is optimal long before the values converge, which is what policy iteration exploits."

If asked to write the backup, say the `(1−done)` mask out loud before you write anything else.

# Further Reading

- Sutton & Barto, chapter 4 — dynamic programming, including the gridworld figures this lab animates.
- Bellman (1957), *Dynamic Programming* — where both the equation and the phrase "curse of dimensionality" come from.
