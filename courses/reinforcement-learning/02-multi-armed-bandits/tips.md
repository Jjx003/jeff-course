# Debugging Guide

**`incremental mean equals the sample mean: False`.** You're either incrementing the count after using it (the divisor must be the *new* count), or multiplying instead of dividing, or updating before bumping. The order is: bump `counts[arm]`, then nudge by `(reward - estimate) / counts[arm]`.

**Epsilon-greedy never settles on the best arm.** Check the direction of your coin flip — `rng.random() < EPSILON` explores; flipping the inequality gives you an agent that explores 90% of the time and looks drunk in the Lab tab.

**UCB crashes with a divide-by-zero or `inf`.** You skipped the untried-arms-first rule. `counts[a] == 0` must short-circuit before the bonus formula ever runs.

**UCB has *worse* regret than epsilon-greedy.** Two usual causes: the bonus uses `t` where it needs `ln(t)` (the bonus never shrinks, so it explores forever — if every pull count sits near 200, this is it), or you took the argmax of the bonus alone and forgot to add the estimates.

**Everything passes but the bars look frozen mid-run.** They aren't — snapshots stream every 25 pulls and the run takes about a second. Drag the run again and watch the first 200 pulls; that's where all the movement is.

# Reading the Lab Tab Like an Exam

Three specific things to find before you call this module done:

1. An arm whose bar sits far from its amber tick at the end. Why is it allowed to stay wrong? (Hint: check its pull count.)
2. The kink in UCB's regret curve where it transitions from "trying everything" to "mostly exploiting." Roughly what step does it happen at?
3. Epsilon-greedy's regret slope after step 1000. Compute what slope you'd predict from $\varepsilon = 0.1$ and the mean gap, and check it against the chart.

# What to Say in an Interview

Bandits are a standard warm-up question. The crisp version:

> "Epsilon-greedy explores uniformly at random forever, so its regret is linear. UCB explores where uncertainty is highest — optimism in the face of uncertainty — and gets logarithmic regret, which is optimal up to constants. In practice epsilon-greedy with a decay schedule is what actually ships, because it's two lines and robust."

# Further Reading

- Sutton & Barto, chapter 2 — the ten-armed testbed this lab is modeled on.
- Lattimore & Szepesvári, *Bandit Algorithms* — the free rabbit hole, if the regret bounds hooked you.
