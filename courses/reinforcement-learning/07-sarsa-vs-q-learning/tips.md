# Debugging Guide

**`target uses the taken action, not the max: False`.** You wrote `np.max(Q[s2])` — that's Q-learning. The unit check rigs `a2` to be the *worst* action precisely so the two formulas disagree. Use `Q[s2, a2]`, full stop.

**Both routes hug the edge.** The same bug in disguise: inside `sarsa_update` you replaced the `a2` you were given — say `a2 = np.argmax(Q[s2])` — or used `Q[s2].max()`. That makes your SARSA a copy of Q-learning: both greedy routes are 13 steps, both online curves sit at −40.5, and `SARSA's greedy route detours away from the edge` prints `False` alongside the unit check. SARSA's `a2` must be the epsilon-greedy draw the harness passes in, which is also the action it takes next. (`Q[s2][a2]` is fine — it is the same number as `Q[s2, a2]`.)

**`terminal update ignores the next state: False`, and everything else passes.** You dropped the terminal mask. Don't expect the training to show it: the goal and cliff cells end the episode on arrival, so their rows of the table are never updated and stay at 0, and the wrongly added term is $\gamma \cdot 0$. Without the mask the lab reproduces the reference exactly — 13 and 17 steps, online −40.5 and −22.5. The unit check, which puts large values in the next state's row, is the only thing that catches it here; with function approximation those rows are not zero and the leak is real.

# Reading the Lab Tab Like an Exam

1. Scrub to the episode-800 snapshots and read the row just above the cliff under each agent. Q-learning's values there are exactly minus the number of steps to the goal (−12 at the left end, −1 next to the goal). SARSA's are roughly 6 to 10 points worse on the ten cells above the cliff (−19 at the left end). Where does that penalty come from, and what does it do to SARSA's argmax one row up?
2. Count the −100 spikes in each online curve's last 200 episodes (the smoothed line's depression tells you without counting). Whose spikes are they, and why do they never stop?
3. After the run: in the playground (Q-learning's table), drop the agent on the top row at column 5. It zigzags down to the edge and then runs right: with a step cost of −1 and no slip, every monotone path is equally short, so ties decide. Now drop it on the top-left corner, (0,0). It never leaves — it bumps the wall until the step cap. Why? (Hint: how often did an epsilon-greedy agent that commutes along the edge ever visit that corner, and what value does an action keep if it is never corrected?)

# What to Say in an Interview

This is a top-three RL interview question. The tight version:

> "Identical training except the target: Q-learning bootstraps off max Q(s') — the greedy policy's value — while SARSA bootstraps off the action actually taken. Q-learning learns the optimal edge path but keeps falling during training because epsilon is still on; SARSA prices its own exploration noise into the values and learns the safe path, earning more online. On-policy methods are conservative around their own noise; off-policy methods learn about a policy they aren't running."

If they follow up with "which would you deploy on a physical robot," the answer is SARSA's family, and now you can say why in one sentence.

# Further Reading

- Sutton & Barto, example 6.6 — the original cliff walk, with the online-return figure this lab reproduces.
- van Seijen et al. (2009), "A Theoretical and Empirical Analysis of Expected Sarsa" — the bridge algorithm from theory.md, done properly.
