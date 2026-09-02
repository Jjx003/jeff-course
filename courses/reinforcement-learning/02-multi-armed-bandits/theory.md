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

- **Epsilon-greedy** with fixed $\varepsilon$ has **linear** regret: it wastes $\varepsilon \cdot \frac{K-1}{K}$ of its pulls forever, even after the answer is obvious. Slope ≈ $\varepsilon \cdot \overline{(\mu^* - \mu_k)}$.
- **UCB** achieves **logarithmic** regret, $O(\ln T)$ — and the Lai–Robbins bound says you cannot beat that order. In the Lab tab this is the difference between a ramp and a curve that flattens.

![Two panels. Left: mean cumulative regret over 400 simulated ten-armed bandits for epsilon-greedy at 0.1 and 0.01 and for UCB with c equal to 2; both epsilon curves grow as straight lines with different slopes while UCB's bends toward flat. Right: the fraction of pulls landing on the true best arm over time, with UCB highest at about 0.9 and epsilon 0.01 climbing slowest.](/courses/reinforcement-learning/02-regret-shapes.svg)

The fix for epsilon-greedy is decaying $\varepsilon_t$ (you'll do exactly that in the Q-learning module); properly tuned decay also reaches logarithmic regret. Note the honest wrinkle in the left panel: $\varepsilon = 0.01$ starts out *worse* than $\varepsilon = 0.1$ — it finds the best arm slowly — and only wins once its shallower slope has had a thousand steps to pay off. Exploration schedules are a bet on how long you'll be playing.

## Why UCB works — where the formula comes from

The bonus $c\sqrt{\ln t / N(a)}$ looks arbitrary until you see it as a confidence interval being run backwards.

> **Derivation (the shape of the bonus):** Hoeffding's inequality says an average of $N$ bounded samples strays more than $\delta$ from its true mean with probability at most $e^{-2N\delta^2}$. Now *choose* how much failure probability you'll tolerate at time $t$ — say $t^{-4}$, shrinking as the run gets longer so total mistakes stay bounded — and solve for the $\delta$ that achieves it:
>
> $$
> e^{-2N\delta^2} = t^{-4} \;\;\Longrightarrow\;\; \delta = \sqrt{\frac{2\ln t}{N}}.
> $$
>
> That is the bonus, constant and all: "the widest the error can plausibly be, given how much I've looked." The $\ln t$ is not decoration — it is the failure tolerance tightening over time, which is what keeps a slow drip of pressure on every arm forever. UCB then acts on estimate + $\delta$: the best the arm could plausibly be. **Optimism in the face of uncertainty** is a confidence interval, evaluated at its top.

The consequences:

- An arm can only be neglected while its bonus is small — which means it has been pulled a lot — which means its estimate is trustworthy. Bad arms are abandoned *only after* the data justifies it.
- Exploration is targeted, not uniform: pulled where uncertainty is high, withheld where it's resolved. Epsilon-greedy explores by rolling dice; UCB explores by bookkeeping.

The $\ln t$ in the numerator keeps a slow drip of pressure on every arm forever — even a written-off arm gets rechecked eventually, just exponentially rarely.

## What deliberately doesn't transfer

Bandits are RL with the hard parts removed, and it pays to name what was removed:

1. **No states** — every pull faces the same situation. Add states and you need value *functions*, not value scalars → module 4.
2. **No delayed consequences** — each reward settles instantly. Add sequels and you need credit assignment → modules 6–10.

But the exploration lesson survives fully intact: an RL agent in a maze that stops exploring too early freezes its own dataset and can never discover the better corridor. When your Q-learning agent in module 6 plateaus at a bad route, you are watching a bandit failure wearing a maze costume.

## The $c$ knob

`UCB_C = 2.0` in the lab. Larger $c$ widens the confidence intervals — more exploration, slower convergence, more robustness to unlucky early draws. Smaller $c$ trusts early estimates — faster when lucky, occasionally catastrophic when an early bad sample buries the best arm. After the checks pass, try `c = 0.3` and watch the regret curve; roughly one seed in five, UCB gets stuck milking a second-best arm for hundreds of pulls. That failure has a name you'll meet again in module 14: over-trusting a proxy built from too little evidence.
