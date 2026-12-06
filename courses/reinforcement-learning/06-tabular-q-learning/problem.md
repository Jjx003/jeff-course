# Tabular Q-Learning

Same kind of world as module 4 — a 6×8 maze with walls, a pit, 10% slip — but the model is gone. No `transitions()`, no probabilities, no lookahead. The agent gets what real agents get: it acts, and the world answers with one sampled $(s, a, r, s')$ at a time.

By the end you will have an agent that learns a near-optimal route through a world it has no rulebook for, from nothing but its own trial and error — the step from planning to learning that every model-free method takes.

## The idea: average the backup instead of computing it

Module 4's `q_from_v` valued an action by averaging over every outcome, weighted by the rulebook's probabilities: $\sum_{s'} P(s' \mid s,a)\,[\,r + \gamma V(s')\,]$. Its `sweep` then set $V(s') = \max_{a'} Q(s', a')$, the value of the best action there. Substitute that in and the same backup is written purely in action values: $\sum_{s'} P(s' \mid s,a)\,[\,r + \gamma \max_{a'} Q(s', a')\,]$. You can no longer compute that sum. But notice what the world does every time you actually take $a$ in $s$: it hands you one $(r, s')$, drawn from *exactly* the distribution that sum averages over. So each experienced transition is one noisy sample of the quantity you want — and module 2 already taught you to average noisy samples one at a time without storing them.

That is the whole of Q-learning:

$$
Q(s,a) \mathrel{+}= \alpha\,\bigl[\underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{target}} - Q(s,a)\bigr]
$$

Three pieces, each one you have met before in a different costume:

- The **target** $r + \gamma \max_{a'} Q(s', a')$ is one sample of what $Q(s,a)$ should equal — module 4's backup, with the sum replaced by the single outcome that happened.
- The bracket, target minus current estimate, is the **TD error** (*temporal difference*): how surprised the table was by this step. It is the "surprise" term of module 2's incremental mean.
- $\alpha$ is the **step size**: how far to move toward each sample. The bandit used $\alpha = 1/N$ to get an exact average; here it is a constant 0.2, which weights recent samples more. That matters because the targets keep shifting as the table itself improves.

> **Key idea:** the target is **bootstrapped** — it contains the table's own current guess, $\max_{a'} Q(s', a')$, in place of the true future value. You are learning a guess from a guess. That self-reference is what lets value propagate backward through the maze one visit at a time, without ever waiting for an episode to finish — and it is what makes the failure modes interesting.

## What to implement

1. `epsilon_schedule` — linear decay from 1.0 to 0.05 over the first 300 episodes, then flat. Explore hard while ignorant, trust the table once it's earned.
2. `epsilon_greedy_action` — the bandit selector, now indexed by state.
3. `q_learning_update` — the update above, with the terminal mask: when `done`, the target is just `r`. The harness also reports `done` at the 150-step cap, a time limit rather than a real ending; module 1's Theory tab explains why the labs accept that simplification.

The harness trains 500 episodes, then evaluates the greedy policy 200 times. Unit checks pin the update arithmetic exactly; training checks require late episodes to beat early ones by 20+ return and the greedy policy to reach the goal in ≥85% of evaluations.

## Watch it in the Lab tab

This is the flagship live-training view. Press **Run** and watch the sequence unfold over about a second (drag the snapshot slider to replay it slowly):

- **Early episodes**: the part of the maze the agent wanders through sinks slowly negative — every step pays −1, so the table first learns that wandering is expensive — while cells it has never reached stay at 0. Then an episode stumbles into the goal and a bright halo appears *one step around the goal* (by the episode-50 snapshot here, both goal-adjacent cells read 5.8): only transitions into the goal carry positive news to propagate.
- **Middle**: value bleeds backward down the corridor, exactly like value iteration's wave — but ragged, because each cell only updates when the agent happens to visit it. Compare the smooth wave of module 4 with this stained-glass version of the same process.
- **Late**: the greedy arrows lock into a route; the return curve's noise collapses as epsilon decays to 0.05.
- The **recorded episodes** are the before/after: "greedy after episode 1" never leaves the start square — for all 150 steps it pushes down into the bottom edge, because after one random episode "down" (bump, stay put) happens to be the least-punished action from the start (−0.59, against −0.81 for up); "greedy after episode 500" is a 26-step commute.

When training finishes, the board becomes a **playground**: click any square to drop the trained agent and watch it navigate from there — including squares it rarely visited, where the table is visibly worse. That unevenness is the honest face of model-free learning: knowledge lives only where experience went.

## Rules of engagement

Write `q_learning_update` from memory — it's the single most important five lines in classical RL. If your maze training goes sideways, resist the urge to fiddle hyperparameters: the reference passes with wide margins (99% success against an 85% bar), so a failure is almost always a logic bug, not a tuning problem. The one exception: training draws its randomness from a single shared generator, so a correct implementation that makes *different* random calls than the docstrings prescribe (say, random tie-breaking in the argmax) lands on a different, possibly unluckier run. If your unit checks pass and a training check narrowly fails, compare your random calls with the docstring before hunting for a bug.
