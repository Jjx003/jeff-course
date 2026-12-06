# Deeper: Bandit Theory

## The incremental mean, and why it's the seed of everything

The lab asks you to keep the average of $n$ rewards without storing them. This is not a trick to memorize — it falls out of the definition of the average in three lines, and the three lines are worth owning because the *shape* they produce is the shape of every algorithm in this course.

> **Derivation (the incremental mean):** The average after $n$ rewards is $\hat{q}_n = \frac{1}{n}\sum_{i=1}^{n} r_i$. Split off the newest reward and recognize the old average in what remains:
>
> $$
> \hat{q}_n = \frac{1}{n}\Bigl(r_n + \sum_{i=1}^{n-1} r_i\Bigr) = \frac{1}{n}\bigl(r_n + (n-1)\,\hat{q}_{n-1}\bigr) = \hat{q}_{n-1} + \frac{1}{n}\bigl(r_n - \hat{q}_{n-1}\bigr).
> $$
>
> The last step is just distributing the $\frac{1}{n}$: the old estimate keeps weight $\frac{n-1}{n}$, the new reward gets weight $\frac{1}{n}$, and rearranging puts it in the form *old estimate, nudged toward the newcomer*. Exact at every step — no approximation anywhere.

> **Key idea:** Read the result as *new estimate = old estimate + step size × (surprise)*. The surprise $r_n - \hat{q}_{n-1}$ is called the **error** — later in the course, the **TD error**. Every learning rule you will implement (Q-learning, SARSA, the policy gradient's baseline) is this exact shape with a different definition of "surprise" and a different choice of step size. When a new update rule confuses you, decompose it into these three parts first.

Two important variants of the step size:

- $1/n$ — true sample mean. Converges, weights all history equally. Right when the world is stationary.
- constant $\alpha$ — exponential recency weighting: old rewards decay as $(1-\alpha)^k$. Right when the world drifts, which is why the gridworld modules use constant $\alpha$: the "world" there includes the agent's own improving behaviour, which is anything but stationary.

## Regret

Let $\mu^* = \max_k \mu_k$. The **regret** after $T$ pulls is

$$
\mathcal{R}(T) = \sum_{t=1}^{T} \left(\mu^* - \mu_{a_t}\right),
$$

the total expected value you forfeited by not pulling the best arm every time. It's a better score than raw reward because it subtracts the luck of the draw.

- **Epsilon-greedy** with fixed $\varepsilon$ has **linear** regret: it wastes $\varepsilon \cdot \frac{K-1}{K}$ of its pulls forever, even after the answer is obvious. Slope ≈ $\varepsilon \cdot \frac{1}{K}\sum_{k=1}^{K}(\mu^* - \mu_k)$ — the average gap over all $K$ arms, best arm included, because the random pick is uniform over all of them. For the lab's arms that is $0.1 \times 1.54 \approx 0.15$ regret per pull.
- **UCB** achieves **logarithmic** regret, $O(\ln T)$ — and the Lai–Robbins bound says you cannot beat that order. In the Lab tab this is the difference between a ramp and a curve that flattens.

![Two panels. Left: mean cumulative regret over 400 simulated ten-armed bandits for epsilon-greedy at 0.1 and 0.01 and for UCB with c equal to 2, over 3000 steps. The epsilon 0.1 curve is close to a straight line; the epsilon 0.01 curve starts steeper while it is still hunting for the best arm, then bends to a shallower slope and crosses below the 0.1 curve around step 2,400; UCB's bends toward flat. Right: the fraction of pulls landing on the true best arm over time, with UCB highest at about 0.9 and epsilon 0.01 climbing slowest.](/courses/reinforcement-learning/02-regret-shapes.svg)

The fix for epsilon-greedy is decaying $\varepsilon_t$ (you'll do exactly that in the Q-learning module); properly tuned decay also reaches logarithmic regret. Note the honest wrinkle in the left panel: $\varepsilon = 0.01$ starts out *worse* than $\varepsilon = 0.1$ — it finds the best arm slowly — and its shallower slope needs until about step 2,440 to pay back the head start, later than the lab's 2000-pull budget. At 2000 pulls the "lazier" explorer is still behind (mean regret 440 vs 412). Exploration schedules are a bet on how long you'll be playing.

## Why UCB works — where the formula comes from

The bonus $c\sqrt{\ln t / N(a)}$ looks arbitrary until you see it as a confidence interval being run backwards.

> **Derivation (the shape of the bonus):** Hoeffding's inequality says an average of $N$ samples that lie in $[0, 1]$ overshoots its true mean by more than $\delta$ with probability at most $e^{-2N\delta^2}$. Now *choose* how much failure probability you'll tolerate at time $t$ — say $t^{-4}$, shrinking as the run gets longer so total mistakes stay bounded — and solve for the $\delta$ that achieves it:
>
> $$
> e^{-2N\delta^2} = t^{-4} \;\;\Longrightarrow\;\; \delta = \sqrt{\frac{2\ln t}{N}}.
> $$
>
> That is the bonus, with $c = \sqrt{2}$ — the classic UCB1 algorithm — for rewards in $[0, 1]$: "the widest the error can plausibly be, given how much I've looked." The $\ln t$ is not decoration — it is the failure tolerance tightening over time, which is what keeps a slow drip of pressure on every arm forever. UCB then acts on estimate + $\delta$: the best the arm could plausibly be. **Optimism in the face of uncertainty** is a confidence interval, evaluated at its top.

The consequences:

- An arm can only be neglected while its bonus is small — which means it has been pulled a lot — which means its estimate is trustworthy. Bad arms are abandoned *only after* the data justifies it.
- Exploration is targeted, not uniform: pulled where uncertainty is high, withheld where it's resolved. Epsilon-greedy explores by rolling dice; UCB explores by bookkeeping.
- Even a written-off arm gets rechecked eventually, just ever more rarely: the $\ln t$ in its bonus keeps growing while its count stands still.

One honest caveat about the constant: the lab's arms pay Gaussian rewards with unit variance, which are not confined to $[0, 1]$, so Hoeffding does not hand you the lab's number. `UCB_C = 2.0` is a tuned choice with the same shape as the derived bonus — the $\sqrt{\ln t / N}$ is the part the theory fixes.

## What deliberately doesn't transfer

Bandits are RL with the hard parts removed, and it pays to name what was removed:

1. **No states** — every pull faces the same situation. Add states and you need value *functions*, not value scalars → module 4.
2. **No delayed consequences** — each reward settles instantly. Add sequels and you need credit assignment → modules 6–10.

But the exploration lesson survives fully intact: an RL agent in a maze that stops exploring too early freezes its own dataset and can never discover the better corridor. When a Q-learning agent stops exploring too early and plateaus at a bad route, you are watching a bandit failure wearing a maze costume; module 6's Theory shows when that can happen and why its own maze escapes it.

## The $c$ knob

`UCB_C = 2.0` in the lab. Larger $c$ widens the confidence intervals — more exploration, slower convergence, more robustness to unlucky early draws. Smaller $c$ trusts early estimates — faster when lucky, occasionally catastrophic when an early bad sample buries the best arm. After the checks pass, try `UCB_C = 0.3` with a few different `SEED` values and watch the regret curve. Over 400 random ten-armed bandits, $c = 0.3$ ends up with the best arm getting fewer than half the pulls in 22% of them, against 7% at $c = 2$ — roughly one bandit in five, UCB milks a second-best arm for hundreds of pulls. (Its *average* regret is actually lower, 142 vs 183: the small constant wins most bets and loses a few badly.) That failure has a name you'll meet again in module 14: over-trusting a proxy built from too little evidence.
