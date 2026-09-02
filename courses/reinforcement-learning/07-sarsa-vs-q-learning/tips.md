# Debugging Guide

**`target uses the taken action, not the max: False`.** You wrote `np.max(Q[s2])` — that's Q-learning. The unit check rigs `a2` to be the *worst* action precisely so the two formulas disagree. Use `Q[s2, a2]`, full stop.

**Both routes hug the edge.** Same bug as above but subtler: you indexed `Q[s2].max()` or `Q[s2][a2]` where `a2` was recomputed greedily somewhere. SARSA's `a2` must be the epsilon-greedy draw the loop actually carries forward.

**Both routes take the top detour.** Inverted: your "Q-learning" copy is on-policy (or you edited the provided function — put it back). The provided `q_learning_update` is the control group; only `sarsa_update` is yours.

**SARSA never reaches the goal greedily.** If you rewrote the terminal mask with a sign slip (`target = r + ...` on `done`), the cliff's −100 leaks into the goal approach and the greedy policy circles. The unit check `terminal update ignores the next state` catches the common form of this.

**Online curves look identical.** Check that the two trainings use their own rng streams (`SEED` and `SEED + 1` in the harness — if you "simplified" that, both agents replay one stream and the comparison muddies).

# Reading the Lab Tab Like an Exam

1. In the SARSA value snapshot at episode 800, read the values along the row just above the cliff, left to right. Why do they get *worse* toward the middle of the board and recover near the goal?
2. Count the −100 spikes in each online curve's last 200 episodes (the smoothed line's depression tells you without counting). Whose spikes are they, and why do they never stop?
3. After the run: in the playground (Q-learning's table), drop the agent on the top row. Does it descend to the edge before heading right, or go right immediately? Explain the choice using the step cost.

# What to Say in an Interview

This is a top-three RL interview question. The tight version:

> "Identical training except the target: Q-learning bootstraps off max Q(s') — the greedy policy's value — while SARSA bootstraps off the action actually taken. Q-learning learns the optimal edge path but keeps falling during training because epsilon is still on; SARSA prices its own exploration noise into the values and learns the safe path, earning more online. On-policy methods are conservative around their own noise; off-policy methods learn about a policy they aren't running."

If they follow up with "which would you deploy on a physical robot," the answer is SARSA's family, and now you can say why in one sentence.

# Further Reading

- Sutton & Barto, example 6.6 — the original cliff walk, with the online-return figure this lab reproduces.
- van Seijen et al. (2009), "A Theoretical and Empirical Analysis of Expected Sarsa" — the bridge algorithm from theory.md, done properly.
