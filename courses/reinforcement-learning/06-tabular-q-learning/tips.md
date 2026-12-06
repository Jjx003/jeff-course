# Debugging Guide

**`terminal update ignores the next state: False`.** The classic. Your target is `r + GAMMA * max(Q[s2])` even when `done` is true, which backs up value *through the end of the episode*. Don't expect training to show it clearly: the goal and pit rows of the table are never updated (episodes end on arrival), so they stay at 0 and the wrongly added term is $\gamma \cdot 0$. Without the mask the lab still trains to a working route (last-50 mean +0.8 against the reference's +5.0, 93% evaluation success against 99%). The whole difference comes from the 35 training episodes cut off by the 150-step cap: those end with `done` true while the next state is an ordinary cell whose row holds real values, so the unmasked target bootstraps from it. Mask only the real endings and bootstrap through the cap, and you reproduce the unmasked run exactly. Every training check still passes, so this unit check, which puts large values in the next state's row, is the only check that fails. With function approximation those rows are not zero, and the same bug quietly corrupts every value near the goal.

**Return curve improves, then collapses toward −150 and stays.** Epsilon schedule is backwards (starts at 0.05, "decays" to 1.0). The agent exploits early — the all-zeros table is optimistic here, so that works reasonably (first-50 mean −85) — then explores ever more randomly (last-50 mean −144). The epsilon curve in the Lab tab shows this instantly — it should slope down.

**Return curve never leaves the floor, and both unit checks fail.** Two suspects: (1) the update writes to `Q[s2, a]` instead of `Q[s, a]`; (2) target and estimate are swapped (`Q[s, a] += alpha * (Q[s, a] - target)`), so every update pushes *away* from the target. Both stay at the −150 floor through all 500 episodes.

**`IndexError: tuple index out of range` inside `env.step`.** Your `epsilon_greedy_action` ignores `s`: `np.argmax(Q)` over the whole table returns a flat index into all 192 entries, and as soon as it exceeds 3 it is not an action.

**Value only ever lights up around the goal.** Value can't propagate because your target reads `max(Q[s])` (current state) instead of `max(Q[s2])` (next state). The two cells next to the goal end near +27, every other cell ends negative, the return stays near the floor, and `single update matches the Bellman target` fails.

# Reading the Lab Tab Like an Exam

1. Scrub the snapshot slider: at episode 100, how many cells deep has goal value propagated? Explain why it's episodes-visited, not sweeps, that set the pace here.
2. Find a square the agent almost never visits (the dead-end pocket). Click it in the playground after training. Is the behaviour from there as good as from the main corridor? Why not?
3. Compare "greedy after episode 150" with "greedy after episode 500." Which segments of the route settled first, and what does that say about the direction value propagates?

# What to Say in an Interview

> "Q-learning is off-policy TD control: behave epsilon-greedy, but bootstrap toward `r + γ max Q(s')` — the greedy policy's value. It converges to Q* in the tabular case under standard conditions. The `done` mask matters: terminal transitions bootstrap nothing. And with function approximation, off-policy + bootstrapping is two-thirds of the deadly triad, which is what replay buffers and target networks are managing."

# Further Reading

- Sutton & Barto, chapter 6 — TD learning; 6.5 is Q-learning.
- Watkins & Dayan (1992), "Q-learning" — the convergence proof, surprisingly readable.
