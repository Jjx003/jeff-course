# Debugging Guide

**`terminal update ignores the next state: False`.** The classic. Your target is `r + GAMMA * max(Q[s2])` even when `done` is true. Falling in the pit teleports `s2` to wherever the env reports, and without the mask you back up value *through the end of the episode*. Fix the mask, and reread why in theory — this bug is the module's real final exam.

**Return curve improves, then collapses to −150 and stays.** Epsilon schedule is backwards (starts at 0.05, "decays" to 1.0). The agent exploits an empty table early, then explores forever. The epsilon curve in the Lab tab shows this instantly — it should slope down.

**Return curve never leaves the floor.** Three suspects in order: (1) update writes to `Q[s2, a]` instead of `Q[s, a]`; (2) target and estimate swapped, so you're doing gradient *ascent on the error*; (3) the action from `epsilon_greedy_action` ignores `s` (e.g. `np.argmax(Q)` over the whole table — returns a flat index, always the same-ish action).

**Greedy arrows look right but evaluation fails.** Look at the recorded episode: if the agent oscillates between two cells, two neighbouring states are each other's argmax — usually caused by updating with `alpha` = 1.0 somewhere or by a sign slip that made one update subtract.

**Value only ever lights up around the goal.** Value can't propagate because your target reads `max(Q[s])` (current state) instead of `max(Q[s2])` (next state). Each cell then learns only its own immediate reward.

# Reading the Lab Tab Like an Exam

1. Scrub the snapshot slider: at episode 100, how many cells deep has goal value propagated? Explain why it's episodes-visited, not sweeps, that set the pace here.
2. Find a square the agent almost never visits (the dead-end pocket). Click it in the playground after training. Is the behaviour from there as good as from the main corridor? Why not?
3. Compare "greedy after episode 150" with "greedy after episode 500." Which segments of the route settled first, and what does that say about the direction value propagates?

# What to Say in an Interview

> "Q-learning is off-policy TD control: behave epsilon-greedy, but bootstrap toward `r + γ max Q(s')` — the greedy policy's value. It converges to Q* in the tabular case under standard conditions. The `done` mask matters: terminal transitions bootstrap nothing. And with function approximation, off-policy + bootstrapping is two-thirds of the deadly triad, which is what replay buffers and target networks are managing."

# Further Reading

- Sutton & Barto, chapter 6 — TD learning; 6.5 is Q-learning.
- Watkins & Dayan (1992), "Q-learning" — the convergence proof, surprisingly readable.
