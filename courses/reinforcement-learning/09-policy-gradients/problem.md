# Policy Gradients

Everything so far learned *values* and read behaviour off them with an argmax. That road has a structural limit: the argmax. It's discrete, brittle, and doesn't exist cleanly when actions are continuous or when you want stochastic behaviour on purpose. Policy-gradient methods take the other road: **parameterize the policy itself and climb its expected return by gradient ascent**.

Write the policy as $\pi_\theta(a \mid s)$ — for us, a softmax over logits computed from the state. The objective is

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[R(\tau)\right],
$$

the expected return of trajectories the policy itself generates. We want $\nabla_\theta J$.

## The problem, and the trick

You can't push a gradient through "sample a trajectory from the environment" — the environment isn't differentiable, and the expectation is over a distribution that *depends on* $\theta$. The escape is one identity, the **log-derivative trick**:

$$
\nabla_\theta \, p_\theta(x) = p_\theta(x)\, \nabla_\theta \log p_\theta(x)
$$

> **Intuition (why a logarithm, of all things):** The identity is just the chain rule for $\log$ read right-to-left — but *why it helps* is the real content. $\nabla p_\theta(x)$ on its own is useless to a sampling algorithm: it's a statement about a probability you'd have to enumerate. Multiplying and dividing by $p_\theta(x)$ rewrites it as *(probability of the sample) × (something evaluated at the sample)* — and anything of that form can be estimated by drawing samples and averaging the something. The log is the price of converting a gradient you can't compute into an average you can simulate. Every "score function" or "REINFORCE-style" estimator in machine learning — here, in variational inference, in discrete latent models — is this one conversion.

Apply it inside the expectation and the environment's dynamics *cancel out of the gradient entirely* (they don't depend on $\theta$ — the full derivation is in Theory), leaving:

> **Theorem (the policy gradient):**
>
> $$
> \nabla_\theta J = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\; G_t\right]
> $$
>
> — an unbiased estimate of the objective's true gradient, computable from nothing but sampled trajectories and the policy's own log-probabilities. No model of the environment appears anywhere in it.

where $G_t$ is the return from step $t$ onward. Read it as an instruction, because it is one:

> Run the policy. For every action taken, compute the gradient that would make that action *more probable*, and scale it by how well things went afterward. Average. Step.

Actions followed by good returns get reinforced; actions followed by bad returns get suppressed. The name of the resulting algorithm is exactly that: **REINFORCE** (Williams, 1992).

![Three panels on a five-action softmax policy. Left: the probability bars before an update, with the sampled action highlighted. Middle: the score, one-hot minus the probability vector — positive on the sampled action, negative on all others, summing to zero. Right: the probabilities after one gradient step, shown for a positive advantage (sampled action up, everything else down) and a negative advantage (the same flow reversed), with dots marking the original values.](/courses/reinforcement-learning/09-pg-update.svg)

Note what the middle panel shows: the score $\mathbf{1}_a - \pi$ sums to zero. An update never creates or destroys probability — it *moves* it, from every other action toward the sampled one (or away, when the advantage is negative). And a negative advantage carries no information about what to do instead; the freed mass just spreads in proportion to what the softmax already believed.

## Three details that make it actually work

**Returns-to-go.** Scale each action's gradient by $G_t$ — the return *from that step on* — not the whole episode's return. An action can't cause rewards that arrived before it. Same average gradient, strictly less variance.

**A baseline.** Subtracting any state-independent constant $b$ from the returns changes nothing in expectation (Theory has the two-line proof) but changes everything in variance. Without it, in CartPole every $G_t$ is positive — *every* action gets reinforced, good and bad alike, and learning only happens through the difference in how hard. With $b = $ mean return, actions are scored against "typical," which is what you meant all along.

![Log-log plot of the standard deviation of the policy-gradient estimate against batch size, for a two-action policy with all-positive rewards of means 10 and 11. Both the raw and the baseline-subtracted estimator fall along one-over-square-root-of-batch-size lines, but the baseline-subtracted line sits an order of magnitude lower; a dashed horizontal line marks the true gradient of 0.21, which the raw estimator's noise dwarfs at every plotted batch size.](/courses/reinforcement-learning/09-baseline-variance.svg)

**Whitening.** Divide the centered returns by their standard deviation. Now "one unit of advantage" means "one standard deviation better than average" regardless of whether episodes last 20 steps or 500 — without it, the effective step size grows with episode length and training destabilizes just as the policy starts succeeding.

All three appear as concrete lines in the next module's lab, and the lab's checks will not pass without them.

## The catch

REINFORCE is beautiful and *loud*. The gradient estimate comes from a handful of sampled trajectories of a stochastic policy in a stochastic world — its variance is enormous, and everything above is a variance-reduction patch. The learning curve you'll see in the next lab lurches and backslides in ways Q-learning's never did. That noise is the price of the direct road, and the entire modern lineage — actor-critic, A2C, PPO, GRPO — is increasingly sophisticated noise management bolted onto the same core identity. When you read those papers later, look for the three ideas above; they're all still there, renamed.

## Why this matters beyond CartPole

One more reason this half of the course exists: **language models are softmax policies.** A transformer producing next-token probabilities has exactly the shape $\pi_\theta(a \mid s)$ — state = the prefix, action = the next token. When a reward arrives only at the end of a generated response (a human preference score, a test passing), the gradient that trains it is *this module's formula*, verbatim. Modules 12–14 cash that observation in.
