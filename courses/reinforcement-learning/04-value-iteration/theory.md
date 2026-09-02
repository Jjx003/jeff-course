# Deeper: Bellman Equations and Dynamic Programming

## Where the Bellman equation comes from

The equation is not an axiom — it falls out of the return's definition in two moves, and watching it fall out is the best protection against ever misremembering it.

> **Derivation (the return is recursive):** Take the return and peel off its first term:
>
> $$
> G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots = r_{t+1} + \gamma \bigl(r_{t+2} + \gamma r_{t+3} + \cdots\bigr) = r_{t+1} + \gamma\, G_{t+1}.
> $$
>
> One reward now, plus a discounted copy of *the same problem starting tomorrow*. Now take expectations of both sides under a policy $\pi$, conditioning on being in state $s$: the left side becomes $V^\pi(s)$ by definition; the right side averages the first reward and the next state's value over what $\pi$ and the world might do. That averaging, written out, is the **Bellman expectation equation**:
>
> $$
> V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\left[r(s,a,s') + \gamma V^\pi(s')\right].
> $$
>
> No new assumption entered — the Markov property is what lets "$G_{t+1}$'s expectation" collapse to "$V^\pi(s')$", a function of the next state alone.

**Intuition:** the equation says a long journey's value is the first step plus the value of wherever the step leaves you. Everything "dynamic programming" means is contained in that: solve the one-step problem, and let the recursion carry it the rest of the way.

For the *best possible* values, replace "average over the policy's actions" with "take the best action" — the **Bellman optimality equation**:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a)\left[r(s,a,s') + \gamma V^*(s')\right].
$$

The move from $\sum_a \pi$ to $\max_a$ carries a real subtlety: an optimal *policy* exists that is greedy everywhere at once, so "best now, then best forever" is self-consistent. Value iteration is nothing more than using the optimality equation as an *assignment* instead of a *condition*: guess $V$, apply the right-hand side everywhere, repeat. Your `sweep` function is one such application.

## Why it converges, and at what speed

> **Theorem (contraction):** The Bellman optimality operator $T$ satisfies $\|TV_1 - TV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$ for any two value functions — one sweep shrinks the worst-case disagreement between them by at least a factor of $\gamma$.

> **Proof sketch:** Fix a state $s$ and let $a^*$ be the maximizing action for $TV_1(s)$. Then $TV_1(s) - TV_2(s) \le \sum_{s'} P(s' \mid s, a^*)\,\gamma\,[V_1(s') - V_2(s')] \le \gamma \|V_1 - V_2\|_\infty$ — the rewards cancel (same action, same world), leaving only the discounted value gap, averaged. Averages can't exceed maxima, and the max over actions only helps the side it's chosen for. Symmetrize and take the max over $s$. The whole proof is "the reward terms cancel and $\gamma$ scales what's left," which is why it survives every generalization you'll meet later.

Since $V^*$ is a fixed point of $T$ ($TV^* = V^*$ is exactly the optimality equation), applying the theorem with $V_2 = V^*$ shows every sweep pulls any starting guess geometrically toward it — and Banach's fixed-point theorem upgrades this to *unique* fixed point, so there is nothing else to converge to. Two consequences you can check against the Lab tab's $\max|\Delta V|$ curve:

1. Convergence is guaranteed from *any* starting guess — zeros, garbage, anything.
2. The error decays geometrically. The contraction factor $\gamma$ is only the *worst case*, though — it's achieved by MDPs where value can circulate forever. In this world every trajectory hits a terminal state within a few dozen steps, so information stops needing to travel and the actual decay is much steeper: the reference run falls from $0.14$ at sweep 20 to $10^{-3}$ by sweep 28. When you see value iteration converge far faster than the $\gamma$-bound predicts, episode termination is usually the reason.

## The information-propagation picture

A sweep is a synchronous one-step lookahead, so after $k$ sweeps, $V$ contains exact information about rewards up to $k$ steps away. That is *literally visible* in the snapshot slider: value spreads from the goal at one cell per sweep, like heat through metal.

![Six small heatmaps of the lab's seven-by-seven grid showing the state-value function after 1, 2, 4, 8, 16 sweeps and at convergence. Green value spreads outward from the goal in the top-right corner one ring of cells per sweep, walls stay dark, and a red basin forms around the pit as the wave reaches it.](/courses/reinforcement-learning/04-value-wave.svg) Every RL method you'll build after this is a way to get the same propagation *without* the model — Q-learning propagates the same information one sampled transition at a time, which is why it needs hundreds of episodes to do what six sweeps do here.

## Where the risk-aversion comes from

The detour around the pit isn't a heuristic; it's the expectation doing its job. For a cell beside the pit, the "walk straight past" action evaluates as

$$
0.85 \cdot (\text{fine}) + 0.075 \cdot (\text{slip away, fine}) + 0.075 \cdot (-25 \text{ and done}),
$$

and the $0.075 \times (-26)$ term (slip + step cost) is enough to lose the argmax to the longer route. Change `slip` to 0 in `make_env` and rerun: the detour disappears. The *policy is a function of the uncertainty*, which is the deepest thing this small lab has to say.

![Three panels of the same grid solved to convergence at slip 0, 0.15, and 0.3, each showing the value heatmap with greedy-policy arrows. At slip 0 the arrows next to the pit point straight past it; with slip on, the pit-adjacent cells turn their arrows away from the pit, trading extra steps for clearance.](/courses/reinforcement-learning/04-slip-policies.svg)

## Policy iteration, and why we skipped it

The classical sibling algorithm alternates full policy *evaluation* (solve $V^\pi$ exactly) with policy *improvement* (greedify). It typically converges in very few improvement rounds because — as the frozen arrows show — the argmax is insensitive to late-digit value changes. Value iteration is the special case where you improve after every single sweep. Modern deep RL mostly descends from the value-iteration side (Q-learning is "asynchronous sampled value iteration"), which is why this lab teaches it first.

## Complexity and the curse

One sweep costs $O(|\mathcal{S}|^2 |\mathcal{A}|)$ in general ($O(|\mathcal{S}| |\mathcal{A}| b)$ with branching factor $b$; ours is 3). That's nothing for 49 states — and hopeless for chess, robot joint angles, or token sequences. **The curse of dimensionality** is why the rest of the course exists: Q-learning removes the need for the model, function approximation removes the need to enumerate states, and policy gradients remove the need for the max.
