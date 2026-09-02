# Tabular Q-Learning

Same kind of world as last module — a 6×8 maze with walls, a pit, 10% slip — but the model is gone. No `transitions()`, no probabilities, no lookahead. The agent gets what real agents get: it acts, and the world answers with one sampled $(s, a, r, s')$ at a time.

Q-learning's move is to run the Bellman backup anyway, on samples instead of expectations:

$$
Q(s,a) \mathrel{+}= \alpha\,\bigl[\underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{target}} - Q(s,a)\bigr]
$$

It's the bandit's incremental mean with a bootstrapped target: instead of averaging rewards, average *reward plus your own best guess about the future*. That self-reference is what lets value propagate backward through the maze — and what makes the failure modes interesting.

## What to implement

1. `epsilon_schedule` — linear decay from 1.0 to 0.05 over the first 300 episodes, then flat. Explore hard while ignorant, trust the table once it's earned.
2. `epsilon_greedy_action` — the bandit selector, now indexed by state.
3. `q_learning_update` — the update above, with the terminal mask: when `done`, the target is just `r`.

The harness trains 500 episodes, then evaluates the greedy policy 200 times. Unit checks pin the update arithmetic exactly; training checks require late episodes to beat early ones by 20+ return and the greedy policy to reach the goal in ≥85% of evaluations.

## Watch it in the Lab tab

This is the flagship live-training view. Press **Run** and watch the sequence unfold over about a second (drag the snapshot slider to replay it slowly):

- **Early episodes**: the board is dark and flat except a bright halo *one step around the goal* — only transitions that touched the goal have anything to propagate.
- **Middle**: value bleeds backward down the corridor, exactly like value iteration's wave — but ragged, because each cell only updates when the agent happens to visit it. Compare the smooth wave of module 4 with this stained-glass version of the same process.
- **Late**: the greedy arrows lock into a route; the return curve's noise collapses as epsilon decays to 0.05.
- The **recorded episodes** are the before/after: "greedy after episode 1" is a drunk walk into a wall; "greedy after episode 500" is a commute.

When training finishes, the board becomes a **playground**: click any square to drop the trained agent and watch it navigate from there — including squares it rarely visited, where the table is visibly worse. That unevenness is the honest face of model-free learning: knowledge lives only where experience went.

## Rules of engagement

Write `q_learning_update` from memory — it's the single most important five lines in classical RL. If your maze training goes sideways, resist the urge to fiddle hyperparameters: with these seeds, every failure in this lab is a logic bug, not a tuning problem.
