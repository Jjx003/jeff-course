# How to Take This Course

**Run everything.** Every lab is designed to be watched, not just graded. Press Run before you've written a line — the starter crashes at your first TODO, which shows you exactly where the harness needs you. Then implement one TODO at a time and Run again.

**Read the environment class once, carefully.** Each lab's environment is 40–80 lines of plain numpy with no library behind it. Ten minutes reading it buys you every debugging session later. Ask: what exactly is a state? What ends an episode? Where does the reward come from?

**Predict before you look.** Before each Run, say out loud what the learning curve should do and what the board should look like. Being wrong in a specific way ("I thought epsilon-greedy would find the best arm faster") is where the learning happens.

**The `(1 - done)` mask is sacred.** When a TODO mentions terminal states, that's not a footnote. Value leaking through the end of an episode is the classic RL bug. In small labs it often changes nothing visible, so the value-learning labs (4, 6, and 7) unit-test the mask directly — watch for the `terminal ...` check line.

**Seeds are fixed; trust the checks.** Every run is deterministic, and the reference solution's numbers are quoted on each Solution page. If a check prints `False`, first compare your implementation to the docstring, especially which random draws it makes and in what order (`rng.random()` for the coin, `rng.integers(...)` for the random action). An implementation that draws random numbers differently can be correct and still land on a different — occasionally unluckier — training run. The unit-check lines test exact arithmetic and never depend on luck.

**Budget for the two hard labs.** Module 10 (REINFORCE) and module 14 (reward hacking) are where most people need a second sitting. That's the design, not a failure.

# A Self-Test Before You Move On

Answer without looking, then check against the reading:

1. What two things does the environment return after each action?
2. Why can't the agent just maximize the immediate reward $r_{t+1}$?
3. Roughly what horizon does $\gamma = 0.95$ correspond to?
4. What is the difference between $V^\pi(s)$ and $Q^\pi(s, a)$?
5. Why does an RL agent's dataset change during training when a supervised learner's doesn't?

If any answer took more than a few seconds, reread that section — the labs assume all five are automatic.

# Further Reading

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) — chapters 1 and 3 cover this module's ground; the whole book is free online and is the field's shared vocabulary.
- David Silver's RL course, lecture 1 — the classic video treatment of the agent-environment loop.
