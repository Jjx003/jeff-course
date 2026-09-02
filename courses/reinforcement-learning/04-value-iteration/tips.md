# Debugging Guide

**Values explode upward sweep after sweep.** You dropped the `done` mask in `q_from_v`. The goal keeps feeding $\gamma V(\text{goal cell})$ back into itself, and at $\gamma = 0.97$ that's a geometric series with no ceiling. The fix is one multiplication: future value only flows when `done` is false.

**Values converge but everything is negative.** You forgot the reward term and are backing up only $\gamma V(s')$ — the step costs dominate. Check that `r` is inside the sum, weighted by `p`.

**`max |ΔV|` bounces instead of decaying.** Your sweep updates $V$ in place while still reading from it (Gauss–Seidel style). That actually *converges faster* when done deliberately, but the lab's checks assume the synchronous version: compute the whole new array from the old one, then swap.

**The policy walks into the pit in evaluation.** Probabilities in `q_from_v` aren't being used — you likely took the first transition instead of summing all three. With slip ignored, the shortest path *is* optimal and the argmax hugs the pit.

**`V(start)` is right but evaluation fails.** Your `greedy_policy` argmax is over the wrong axis. `Q.argmax(axis=1)` gives one action per state; `axis=0` gives one state per action, which produces a policy of pure nonsense that still type-checks.

# Reading the Lab Tab Like an Exam

1. Set the snapshot slider to sweep 3. How far from the goal has any value propagated? Predict the number for sweep 5, then check.
2. Find the cell where the policy arrow points *away* from the shortest path to the goal. Explain the arrow using the slip probability.
3. In the $\max|\Delta V|$ curve, roughly where does the fast structural phase end and the slow geometric tail begin? What is the board doing during the tail?

# What to Say in an Interview

> "Value iteration applies the Bellman optimality backup as an update rule. It converges because the backup is a γ-contraction in max norm — each sweep cuts the error by γ, from any initialization. In practice the greedy policy is optimal long before the values converge, which is what policy iteration exploits."

If asked to write the backup, say the `(1−done)` mask out loud before you write anything else.

# Further Reading

- Sutton & Barto, chapter 4 — dynamic programming, including the gridworld figures this lab animates.
- Bellman (1957), *Dynamic Programming* — where both the equation and the phrase "curse of dimensionality" come from.
