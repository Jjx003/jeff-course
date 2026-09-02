# MDPs and Value Iteration

This is the one module where you get to cheat: the environment hands you its full model. `env.transitions(s, a)` returns every possible outcome of every action — probabilities, rewards, terminal flags. When you know the model, you don't need episodes, exploration, or luck. Pure arithmetic solves the world.

The world: a 7×7 grid with walls, a pit, and a 15% slip chance (your action gets swapped for a perpendicular one). Start bottom-left, goal top-right (+30), pit (−25), every step −1, discount $\gamma = 0.97$.

## What to implement

1. `q_from_v` — the one-step lookahead that turns a state-value guess $V$ into action values:
   $$Q(s,a) = \sum_{s'} P(s' \mid s,a)\,\bigl[r + \gamma V(s')\,\mathbb{1}[\text{not done}]\bigr]$$
   The `done` mask is load-bearing: terminal states must contribute no future value.
2. `sweep` — one Bellman-optimality sweep: $V_{new}(s) = \max_a Q(s,a)$, plus the convergence measure $\delta = \max_s |V_{new}(s) - V(s)|$.
3. `greedy_policy` — read the policy off the table: per-state argmax.

The harness sweeps until $\delta < 10^{-3}$, then evaluates the greedy policy by actually running it 200 times in the slippery world.

## Watch it in the Lab tab

This lab has the single most instructive animation in classical RL. Press **Run**, drag the *value snapshot* slider back to sweep 1, and step forward:

- **Sweep 1**: only cells touching the goal know anything. The rest of the board is flat.
- **Sweeps 2–5**: value ripples outward from the goal, one step per sweep — because each sweep extends the lookahead horizon by exactly one move.
- Around the **pit**, value dips into a red basin — and watch the arrows: the greedy policy learns to give the pit a wider berth than the shortest path would, because a 15% slip near a −25 pit is bad arithmetic. Nobody programmed "be careful"; it fell out of the max over expected values.
- Notice how early the **arrows** stop changing compared to the numbers. The policy is usually optimal long before $V$ converges — a preview of why "policy iteration" exists.

The recorded episodes show greedy rollouts after sweeps 1 and 3 (myopic, wanders) versus after convergence (direct, careful). When the run finishes, **click any square** to drop the agent there and watch the plan execute — including the occasional slip and recovery.

## Rules of engagement

Write `q_from_v` from the equation, not from the docstring. The Bellman backup is the most-asked whiteboard formula in RL interviews, and the `(1 - done)` mask is the part interviewers watch for.
