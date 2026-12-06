# Deeper: Bellman Equations and Dynamic Programming

## The other Bellman equation

The main page derived the optimality equation from the recursive return $G_t = r_{t+1} + \gamma\, G_{t+1}$: one reward now, plus a discounted copy of *the same problem starting tomorrow*. The same two moves, run under a fixed policy instead of the best one, give a second equation that module 7 will need.

> **Derivation (the Bellman expectation equation):** Start from $G_t = r_{t+1} + \gamma\, G_{t+1}$ and take expectations of both sides under a policy $\pi$, conditioning on being in state $s$: the left side becomes $V^\pi(s)$ by definition; the right side averages the first reward and the next state's value over what $\pi$ and the world might do. That averaging, written out, is the **Bellman expectation equation**:
>
> $$
> V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\left[r(s,a,s') + \gamma V^\pi(s')\right].
> $$
>
> The only assumption used is the Markov property, which is built into the definition of an MDP: it is what lets "$G_{t+1}$'s expectation" collapse to "$V^\pi(s')$", a function of the next state alone.

**Intuition:** the equation says a long journey's value is the first step plus the value of wherever the step leaves you. Everything "dynamic programming" means is contained in that: solve the one-step problem, and let the recursion carry it the rest of the way.

For the *best possible* values, replace "average over the policy's actions" with "take the best action" and you are back at the main page's **Bellman optimality equation**:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a)\left[r(s,a,s') + \gamma V^*(s')\right].
$$

The move from $\sum_a \pi$ to $\max_a$ carries a real subtlety: an optimal *policy* exists that is greedy everywhere at once, so "best now, then best forever" is self-consistent. Value iteration is nothing more than using the optimality equation as an *assignment* instead of a *condition*: guess $V$, apply the right-hand side everywhere, repeat. Your `sweep` function is one such application.

## Why it converges, and at what speed

> **Theorem (contraction):** The Bellman optimality operator $T$ satisfies $\|TV_1 - TV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$ for any two value functions — one sweep shrinks the worst-case disagreement between them by at least a factor of $\gamma$.

> **Proof sketch:** Fix a state $s$ and let $a^*$ be the maximizing action for $TV_1(s)$. Then $TV_1(s) - TV_2(s) \le \sum_{s'} P(s' \mid s, a^*)\,\gamma\,[V_1(s') - V_2(s')] \le \gamma \|V_1 - V_2\|_\infty$ — the rewards cancel (same action, same world), leaving only the discounted value gap, averaged. Averages can't exceed maxima, and the max over actions only helps the side it's chosen for. Symmetrize and take the max over $s$. The whole proof is "the reward terms cancel and $\gamma$ scales what's left," which is why it survives every generalization you'll meet later.

Since $V^*$ is a fixed point of $T$ ($TV^* = V^*$ is exactly the optimality equation), applying the theorem with $V_2 = V^*$ shows every sweep pulls any starting guess geometrically toward it — and Banach's fixed-point theorem upgrades this to *unique* fixed point, so there is nothing else to converge to. Two consequences you can check against the Lab tab's $\max|\Delta V|$ curve:

1. Convergence is guaranteed from *any* starting guess — zeros, garbage, anything.
2. The error shrinks at least geometrically. The contraction factor $\gamma$ is only the *worst case*, though — it's achieved by MDPs where value can circulate forever. In this world the greedy policy finishes almost every episode quickly (median 13 steps, 99% within 21), so once the lookahead covers those paths, information stops needing to travel and the decay *accelerates*. The reference run's $\max|\Delta V|$ goes 24.5 at sweep 1, 6.6 at sweep 10, 0.14 at sweep 20, and below $10^{-3}$ at sweep 28 — a shrink factor per sweep of about 0.87 early, 0.68 in the middle, and 0.51 at the end, against the bound's 0.97. On a log scale that is a curve bending downward, not a straight line. When you see value iteration converge far faster than the $\gamma$-bound predicts, episode termination is usually the reason.

## The information-propagation picture

A sweep is a synchronous one-step lookahead, so after $k$ sweeps, $V$ contains exact information about rewards up to $k$ steps away. That is *literally visible* in the snapshot slider: value spreads from the goal at one cell per sweep, like heat through metal.

![Six small heatmaps of the lab's seven-by-seven grid showing the state-value function after 1, 2, 4, 8, 16 sweeps and at convergence. Green value spreads outward from the goal in the top-right corner one ring of cells per sweep and walls stay dark. At convergence the darkest cells are the pocket behind the wall and the start, the places farthest from the goal, while the cells beside the pit keep healthy values because they sit on the main route.](/courses/reinforcement-learning/04-value-wave.svg)

Every RL method you'll build after this is a way to get the same propagation *without* the model — Q-learning propagates the same information one sampled transition at a time, which is why it needs hundreds of episodes to do what 28 sweeps do here (and the greedy arrows here stop changing after sweep 16).

## Where the risk-aversion comes from

Caution around the pit isn't a heuristic; it's the expectation doing its job. For a cell beside the pit, any action whose sideways slip lands in the pit evaluates as

$$
0.85 \cdot (\text{intended move}) + 0.075 \cdot (\text{slip the safe way}) + 0.075 \cdot (-26 \text{ and done}),
$$

where the $-26$ is the pit's $-25$ plus the step cost, with no future after it. That last term costs the action roughly $0.075 \times (26 + V(s'))$ relative to a safe move, about 3 to 4 points here. Whether it changes the arrow depends on what else is on offer:

- **No safer route: the risk is priced, not avoided.** Every route to the goal passes (2,4) or (2,6), beside the pit, and moving up from either one risks the sideways slip. Their arrows point up, past the pit, at every slip setting; the risk shows up only in their values, which fall as the slip grows.
- **A safer route exists: the arrow bends.** At (3,5), directly below the pit, "right" walks along the pit's edge with the pit one sideways slip away, while "down" detours two extra steps with no pit exposure. With no slip, right wins; at `slip = 0.15`, down wins by 0.004; at `slip = 0.3`, down wins clearly.

The main page's prediction Answer has the action values behind each of those verdicts. The *policy is a function of the uncertainty*, which is the deepest thing this small lab has to say — and the knife edge at `slip = 0.15` is a useful reminder that "optimal" can hinge on a few thousandths.

![Three panels of the same grid solved to convergence at slip 0, 0.15, and 0.3, each showing the value heatmap with greedy-policy arrows. At every slip setting the cells beside the pit on the routes to the goal point straight past it; only the cell directly beneath the pit bends away, a knife edge at slip 0.15 and clear at slip 0.3.](/courses/reinforcement-learning/04-slip-policies.svg)

## Policy iteration, and why we skipped it

The classical sibling algorithm alternates full policy *evaluation* (solve $V^\pi$ exactly) with policy *improvement* (greedify). It typically converges in very few improvement rounds because — as the frozen arrows show — the argmax is insensitive to late-digit value changes. Value iteration is the special case where you improve after every single sweep. Modern deep RL mostly descends from the value-iteration side (Q-learning is "asynchronous sampled value iteration"), which is why this lab teaches it first.

## Complexity and the curse

One sweep costs $O(|\mathcal{S}|^2 |\mathcal{A}|)$ in general ($O(|\mathcal{S}| |\mathcal{A}| b)$ with branching factor $b$; ours is 3). That's nothing for 49 states — and hopeless for chess, robot joint angles, or token sequences. **The curse of dimensionality** is why the rest of the course exists: Q-learning removes the need for the model, function approximation removes the need to enumerate states, and policy gradients remove the need for the max.
