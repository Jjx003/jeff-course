# Policy Gradients

Everything so far learned *values* and read behaviour off them with an argmax. That road has a structural limit: the argmax. It's discrete, brittle, and doesn't exist cleanly when actions are continuous or when you want stochastic behaviour on purpose. Policy-gradient methods take the other road: **parameterize the policy itself and climb its expected return by gradient ascent**.

Write the policy as $\pi_\theta(a \mid s)$ — for us, a softmax over logits computed from the state. The objective is

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau)\right],
$$

the expected return of trajectories the policy itself generates. Here $\theta$ is the vector of the policy's parameters, a **trajectory** $\tau = (s_0, a_0, r_1, s_1, a_1, r_2, \ldots)$ is one full episode, and $R(\tau)$ is its total return. We want $\nabla_\theta J$.

## The problem, and the trick

You can't push a gradient through "sample a trajectory from the environment" — the environment isn't differentiable, and the expectation is over a distribution that *depends on* $\theta$. The escape is one identity, the **log-derivative trick**:

$$
\nabla_\theta \, p_\theta(x) = p_\theta(x)\, \nabla_\theta \log p_\theta(x)
$$

> **Intuition (why a logarithm, of all things):** The identity is just the chain rule for $\log$ read right-to-left — but *why it helps* is the real content. $\nabla p_\theta(x)$ on its own is useless to a sampling algorithm: it's a statement about a probability you'd have to enumerate. Multiplying and dividing by $p_\theta(x)$ rewrites it as *(probability of the sample) × (something evaluated at the sample)* — and anything of that form can be estimated by drawing samples and averaging the something. The log is the price of converting a gradient you can't compute into an average you can simulate. The factor $\nabla_\theta \log p_\theta(x)$ has a name, the **score function** (or just "the score"): the direction in parameter space that makes the sample $x$ more probable. Every "score-function" or "REINFORCE-style" estimator in machine learning — here, in variational inference, in discrete latent models — is this one conversion.

Apply it to the objective and the environment's dynamics *cancel out of the gradient entirely*, because they don't depend on $\theta$. The derivation is three lines:

> **Derivation (the policy gradient):** A trajectory's probability is a product of the start-state distribution, the policy's choices, and the world's transitions:
>
> $$
> p_\theta(\tau) = p(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t).
> $$
>
> Differentiate the objective and apply the identity with $x = \tau$:
>
> $$
> \nabla_\theta J = \nabla_\theta \sum_\tau p_\theta(\tau)\, R(\tau) = \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau) = \mathbb{E}_{\tau \sim \pi_\theta}\bigl[\nabla_\theta \log p_\theta(\tau)\, R(\tau)\bigr].
> $$
>
> The log turns the product into a sum, and only the policy's terms contain $\theta$: $p(s_0)$ and every $P(s_{t+1} \mid s_t, a_t)$ have zero gradient. What survives is
>
> $$
> \nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t).
> $$
>
> One refinement remains. An action cannot affect rewards that arrived before it, so in step $t$'s term the whole-episode $R(\tau)$ can be cut down to the return from that step on, $G_t$, without changing the expectation. Theory gives that argument in two lines. The result is the theorem below.

That leaves:

> **Theorem (the policy gradient):**
>
> $$
> \nabla_\theta J = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\; G_t\right]
> $$
>
> — an unbiased estimate of the objective's true gradient, computable from nothing but sampled trajectories and the policy's own log-probabilities. No model of the environment appears anywhere in it.

where $G_t$ is the return from step $t$ onward. (Stated this way the theorem is exact for undiscounted returns. With a discount $\gamma < 1$ the exact gradient carries an extra factor $\gamma^t$ on step $t$'s term; practice, including module 10's lab, drops it and accepts the small bias.) Read it as an instruction, because it is one:

> Run the policy. For every action taken, compute the gradient that would make that action *more probable*, and scale it by how well things went afterward. Average. Step.

Actions followed by good returns get reinforced; actions followed by bad returns get suppressed. The name of the resulting algorithm is exactly that: **REINFORCE** (Williams, 1992).

> **Definition:** The number that scales an action's score is its **advantage**, $A_t$: how much better things went after step $t$ than some reference level. In the bare theorem $A_t = G_t$; once you subtract a baseline $b$ (below), $A_t = G_t - b$. A positive advantage makes the taken action more probable, a negative one less.

![Three panels on a five-action softmax policy. Left: the probability bars before an update, with the sampled action highlighted. Middle: the score, one-hot minus the probability vector — positive on the sampled action, negative on all others, summing to zero. Right: the probabilities after one gradient step, shown for a positive advantage (sampled action up, everything else down) and a negative advantage (the same flow reversed), with dots marking the original values.](/courses/reinforcement-learning/09-pg-update.svg)

Note what the middle panel shows: the score $\mathbf{1}_a - \pi$ sums to zero. An update never creates or destroys probability — it *moves* it, from every other action toward the sampled one (or away, when the advantage is negative). And a negative advantage carries no information about what to do instead. The freed mass does not even spread evenly: with learning rate $\eta$, a negative-advantage update changes the logit of every other action $b$ by $+\eta\,|A|\,\pi(b)$, so actions the softmax already favours gain the most, and a very unlikely action can end up with slightly *less* probability than before.

## Three details that make it actually work

**Returns-to-go.** Scale each action's gradient by $G_t$ — the return *from that step on* — not the whole episode's return. An action can't cause rewards that arrived before it. Same average gradient, and usually much less variance, because the dropped terms were pure noise.

**A baseline.** Subtract any baseline $b$ from the returns. As long as $b$ does not depend on the action taken (it may depend on the state), the gradient's expectation is unchanged, and Theory has the two-line proof. Its variance can drop enormously. Without it, in CartPole every $G_t$ is positive — *every* action gets reinforced, good and bad alike, and learning only happens through the difference in how hard. With $b = $ mean return, actions are scored against "typical," which is what you meant all along. The lab's batch mean is a slight exception: it includes each step's own return, so it depends a little on that step's action, and the resulting bias shrinks like $1/\text{batch size}$.

![Log-log plot of the standard deviation of the policy-gradient estimate against batch size, for a two-action policy with all-positive rewards of means 10 and 11. Both the raw and the baseline-subtracted estimator fall along one-over-square-root-of-batch-size lines, but the baseline-subtracted line sits an order of magnitude lower; a dashed horizontal line marks the true gradient of 0.21, which the raw estimator's noise dwarfs at every plotted batch size.](/courses/reinforcement-learning/09-baseline-variance.svg)

**Whitening.** Divide the centered returns by their standard deviation. Now "one unit of advantage" means "one standard deviation better than average" regardless of whether episodes last 20 steps or 500. Without it, the effective step size grows with episode length: in the next module's CartPole run the standard deviation of the returns-to-go grows from about 7 in the first batch to about 25 once episodes last hundreds of steps, so the same learning rate takes steps three to four times larger just as the policy starts succeeding.

All three appear as concrete lines in the next module's lab. On the lab's fixed seed, even raw returns-to-go, with no baseline and no whitening, happen to solve CartPole. What the three buy is *reliability*. Measured on nine seeds (the lab's and eight others), the full recipe passed the lab's checks on all nine. Raw returns-to-go failed on five, and so did centering without the std division, which is the one variant that fails on the lab's own seed. On other seeds that variant can collapse to 10-step episodes and never recover.

## The catch

REINFORCE is beautiful and *loud*. The gradient estimate comes from a handful of sampled trajectories of a stochastic policy in a stochastic world — its variance is enormous, and everything above is a variance-reduction patch. The learning curve you'll see in the next lab lurches and backslides in ways Q-learning's never did. That noise is the price of the direct road, and the entire modern lineage — actor-critic, A2C, PPO, GRPO — is increasingly sophisticated noise management bolted onto the same core identity. When you read those papers later, look for the three ideas above; they're all still there, renamed.

## Why this matters beyond CartPole

One more reason this half of the course exists: **language models are softmax policies.** A transformer producing next-token probabilities has exactly the shape $\pi_\theta(a \mid s)$ — state = the prefix, action = the next token. When a reward arrives only at the end of a generated response (a human preference score, a test passing), the gradient that trains it is *this module's formula*, verbatim. Modules 12–14 cash that observation in.
