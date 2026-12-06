# MDPs and Value Iteration

This is the one module where you get to cheat: the environment hands you its full model. `env.transitions(s, a)` returns every possible outcome of every action — probabilities, rewards, terminal flags. When you know the model, you don't need episodes, exploration, or luck. Pure arithmetic solves the world.

The world: a 7×7 grid with walls, a pit, and a 15% slip chance (your action gets swapped for one of the two perpendicular ones, 7.5% each). Start bottom-left, goal top-right (+30), pit (−25), every step −1, discount $\gamma = 0.97$.

By the end you will have computed the best possible behaviour for this world exactly, and you will have written the one equation every later value-based algorithm in the course is an approximation of.

## The idea: plan with the model

Module 1 set up the loop: in state $s$ you pick an action $a$, and the world answers with a reward $r$ and a next state $s'$. The formal name for a world like that is a **Markov decision process** (MDP), and the word *Markov* means the state is enough: where you can go next depends on where you are and what you do, not on how you got there. The Theory tab of module 1 draws one as a graph.

What makes this module special is that you are handed the MDP's rulebook. `env.transitions(s, a)` answers "what happens if I take $a$ in $s$?" exactly — as a list of outcomes, each with a probability $P(s' \mid s, a)$, a next state $s'$, a reward $r$, and a flag saying whether the episode ends there. With that list you can compute the value of every state without playing a single episode, because values obey a recursion.

> **Derivation (the Bellman optimality equation):** Module 1 defined the return as all future reward, discounted: $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots$. Factor $\gamma$ out of everything after the first reward and what is left in the bracket is the return from the next step:
>
> $$G_t = r_{t+1} + \gamma\,\bigl(r_{t+2} + \gamma r_{t+3} + \cdots\bigr) = r_{t+1} + \gamma\, G_{t+1}.$$
>
> Now suppose that from the next state onward you act as well as possible. The expected value of $G_{t+1}$ is then, by definition, $V^*(s')$ — the best achievable value of wherever you landed. So the value of taking $a$ now is the probability-weighted average, over the outcomes, of reward plus discounted best-future; and the value of the state is that number for the best action:
>
> $$V^*(s) = \max_a \sum_{s'} P(s' \mid s,a)\,\bigl[\,r + \gamma\, V^*(s')\,\bigr].$$

Read that equation as a recipe with two steps. The sum is a **one-step lookahead**: for one action, average over where the slippery floor might send you. The max then picks the best action. Here is the recipe carried out for one real cell of this lab's grid — the one directly to the right of the pit — using the values the lab converges to:

![A tree of one Bellman backup for the cell directly right of the pit. At the bottom, the three outcomes of the action up: moved up with probability 0.85, slipped into the wall and stayed put with probability 0.075, and slipped into the pit with probability 0.075 for minus 26 and no future. They combine into Q of s, up equals 22.23. The four action values, 20.84 for right, 22.23 for up, 15.10 for down and minus 18.73 for left, feed a max, giving the new value 22.23.](/courses/reinforcement-learning/04-bellman-backup.svg)

The equation is a *condition* the true values satisfy. **Value iteration** turns it into an *update*: start with $V = 0$ everywhere, apply the right-hand side to every state to get a new $V$, and repeat. One pass over every state is a **sweep**. After $k$ sweeps, $V$ has seen $k$ steps into the future, and the Theory tab proves the process converges to the one true $V^*$ from any starting guess.

> **Pitfall:** the terminal flag. When an outcome ends the episode there is no "after", so its contribution is just $r$ — no $\gamma V(s')$ term. In this particular world a missing mask is invisible in the final answer: terminal cells are absorbing with value exactly 0, so the wrongly included term is $\gamma \cdot 0$ and $V(\text{start})$ still comes out at 5.714. That is exactly why the harness tests `q_from_v` directly — it plants $V = 100$ on the goal cell and backs up the cell below it, where the right answer is 24.5 and a missing mask gives 106.95. The mask matters whenever terminal values are not pinned to zero — a nonzero initial guess, or a function approximator that generalizes into terminal states — and then value leaks through the end of the episode.

## What to implement

1. `q_from_v` — the one-step lookahead that turns a state-value guess $V$ into action values:
   $$Q(s,a) = \sum_{s'} P(s' \mid s,a)\,\bigl[r + \gamma V(s')\,\mathbb{1}[\text{not done}]\bigr]$$
   The `done` mask means terminal outcomes contribute their reward and no future value; the harness's first check tests exactly that.
2. `sweep` — one Bellman-optimality sweep: $V_{new}(s) = \max_a Q(s,a)$, plus the convergence measure $\delta = \max_s |V_{new}(s) - V(s)|$.
3. `greedy_policy` — read the policy off the table: per-state argmax.

The harness sweeps until $\delta < 10^{-3}$, then evaluates the greedy policy by actually running it 200 times in the slippery world.

## Watch it in the Lab tab

This lab has the single most instructive animation in classical RL. Press **Run**, drag the *value snapshot* slider back to sweep 1, and step forward:

- **Sweep 1**: only cells touching the goal know anything. The rest of the board is flat.
- **Sweeps 2–5**: value ripples outward from the goal, one step per sweep — because each sweep extends the lookahead horizon by exactly one move.
- Look at the **pit's neighbours**. They are not a dark basin: at convergence they sit between 14.6 and 26.3 on a board that runs from 5.3 to 28.5, because each is only a few steps from the goal. The darkest cells are the far corners — the top-left pocket (5.3) and the start (5.7). Here distance costs more than danger. If the danger shows up anywhere, it is in the arrows: look at the four arrows around the pit, and keep what you see for the prediction question at the bottom of this page.
- Notice how early the **arrows** stop changing compared to the numbers. Here the greedy arrows never change after sweep 16, while $V$ needs 28 sweeps to settle — a preview of why "policy iteration" exists.

The recorded episodes show greedy rollouts after sweeps 1 and 3 (myopic, wanders) versus after convergence (direct: along the bottom, then straight up the column beside the pit, 12 steps when nothing slips). When the run finishes, **click any square** to drop the agent there and watch the plan execute — including the occasional slip and recovery.

## Rules of engagement

Write `q_from_v` from the equation, not from the docstring. The Bellman backup is the most-asked whiteboard formula in RL interviews, and the `(1 - done)` mask is the part interviewers watch for.

**Predict before you experiment:** once your checks pass, set `slip` to 0 in `make_env` and run again, then try `slip=0.3`. What happens to the arrows on the cells next to the pit — and why? One of them already does something odd at the default `slip = 0.15`.

> **Answer:** Of the four cells next to the pit, only one arrow changes: the cell directly below the pit, (3,5). (Arrows elsewhere on the board may flip between equally short routes; those are ties, not caution.) At `slip = 0` it points right, along the pit's edge, toward the goal column (right is worth 23.56, down 20.19). At `slip = 0.15` it points down and around, by a hair: down 14.631 against right 14.627, a margin of 0.004. At `slip = 0.3` the detour wins clearly, 8.19 against 5.52. The cell above the pit, (1,5), points up, away from it, at every setting. The cells at (2,4) and (2,6) point up, straight past the pit, at every slip setting — they have no choice, because every route to the goal must pass one of them. There the risk is not avoided; it is *priced in*: (2,4) is worth 23.56 with no slip, 18.46 at `slip = 0.15`, and 12.51 at `slip = 0.3`. Nobody programmed "be careful". The caution is the 7.5% (or 15%) chance of being shoved into the pit, averaged inside the backup's max over expected values, and it changes an arrow only where a safer route exists. The Theory tab shows all three slip settings side by side.
