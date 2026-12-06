# Debugging Guide

**`incremental mean equals the sample mean: False`.** Either you divide by the count *before* bumping it (the divisor must be the *new* count — dividing by the old one also divides by zero on an arm's first pull, and the regret explodes to about 2,700), or you multiply instead of dividing. The order is: bump `counts[arm]`, then nudge by `(reward - estimate) / counts[arm]`.

**Epsilon-greedy never settles on the best arm.** Check the direction of your coin flip — `rng.random() < EPSILON` explores; flipping the inequality gives you an agent that explores 90% of the time. The reference epsilon-greedy puts 90% of its pulls on the best arm; the flipped one manages 19%, and its regret goes from 350 to about 2,770.

**UCB prints `RuntimeWarning: divide by zero` on stderr.** You skipped the untried-arms-first rule. With numpy it happens to still work: `ln(t) / 0` becomes `inf` (and `0 / 0` becomes `nan` at `t = 1`), and `np.argmax` picks the first such arm — exactly what the guard does, so every check still passes. Write the guard anyway: the result leans on numpy's `inf`/`nan` conventions, and in plain Python the same line raises `ZeroDivisionError`.

**UCB has *worse* regret than epsilon-greedy.** Two usual causes, both of which fail `less regret than epsilon-greedy`. The bonus uses `t` where it needs `ln(t)`: the bonus then swamps the estimates, the pull counts spread across all ten arms (151 to 328 each in the reference seed), and regret reaches about 2,780. Or you took the argmax of the bonus alone and forgot to add the estimates: UCB degenerates into strict round-robin, exactly 200 pulls per arm, and regret about 3,090.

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
