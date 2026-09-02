# Deeper: Derivations and the Family Tree

## The policy gradient theorem, honestly derived

Let $\tau = (s_0, a_0, s_1, a_1, \ldots)$ and $R(\tau)$ its return. The probability of a trajectory factors as

$$
p_\theta(\tau) = p(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t).
$$

Then:

$$
\nabla_\theta J
= \nabla_\theta \int p_\theta(\tau) R(\tau)\, d\tau
= \int p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)\, d\tau
$$

using the log-derivative identity. Now take the log of the factored $p_\theta(\tau)$: it's a *sum*, and the $p(s_0)$ and $P(s' \mid s, a)$ terms **do not contain $\theta$** — their gradients vanish. What survives:

$$
\nabla_\theta J = \mathbb{E}_\tau\Bigl[\Bigl(\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Bigr) R(\tau)\Bigr].
$$

The environment's dynamics disappeared from the gradient without ever being known. That is the entire magic: you can climb the return of a black-box world.

The returns-to-go refinement replaces $R(\tau)$ with $G_t$ per step; the proof that discarding pre-$t$ rewards is legal is the same causality argument as the baseline proof below.

## Why baselines are free

> **Claim:** $\mathbb{E}\left[\nabla_\theta \log \pi_\theta(a \mid s)\, b\right] = 0$ for any $b$ not depending on $a$ — so subtracting a baseline from the returns leaves the gradient's expectation untouched.

> **Proof:**
>
> $$
> \mathbb{E}_a\left[\nabla \log \pi(a \mid s)\right]
> = \sum_a \pi(a \mid s) \frac{\nabla \pi(a \mid s)}{\pi(a \mid s)}
> = \nabla \sum_a \pi(a \mid s)
> = \nabla 1 = 0.
> $$
>
> Probabilities sum to one; the gradient of one is zero. Two lines, and both worth internalizing rather than nodding past: the first is the log-derivative trick run in reverse, and the second is the constraint "$\pi$ is a distribution" doing actual work. $\blacksquare$

So a baseline shifts nothing in expectation — but it can slash the variance, because it centers the scores. The variance-optimal baseline is close to $V(s)$; the batch mean is the poor man's version and works startlingly well.

> **Key idea:** "Unbiased for any $b$" is a *license to engineer*. The whole modern advantage-estimation literature — learned critics, GAE, GRPO's group means — lives inside the free space this two-line proof opens: you may subtract anything action-independent, so subtract whatever most cancels the noise. When you read those papers, this proof is the reason nobody has to re-justify the subtraction.

## The softmax gradient you'll implement twice

For a softmax policy with logits $z$, the score function has a closed form worth memorizing:

$$
\nabla_{z} \log \pi(a) = \mathbf{1}_a - \pi
$$

— one-hot of the taken action minus the probability vector. Sanity checks: it's zero-sum (logit shifts don't matter), it vanishes as $\pi(a) \to 1$ (a certain action has nothing to learn), and if you chain it with linear logits $z = W s$ you get the outer product $(\mathbf{1}_a - \pi)\, s^\top$ — precisely the line in the CartPole lab. In the char-LM lab the same expression updates one row of a logits table. Same three symbols, both times.

## The family tree, so the names slot in

| Method | What it adds over plain REINFORCE |
|---|---|
| REINFORCE + baseline | batch-statistic baseline (this course) |
| Actor-critic | learn $V_\phi(s)$ as the baseline; bootstrap it TD-style — marrying the two halves of this course |
| A2C | actor-critic with the *advantage* $A = Q - V$ as the score, batched |
| TRPO | constrain each update's KL to the previous policy (trust region) |
| PPO | same intent as TRPO via a cheap clipped ratio — the workhorse of RLHF |
| GRPO | drop the critic; baseline = mean reward of a *group* of samples for the same prompt — which is exactly the batch-mean baseline you implement in module 13 |

Two things worth noticing. First, actor-critic methods are not a third paradigm — they are this module's estimator with module 6's machinery supplying the baseline. Second, the 2024-era GRPO used to train frontier reasoning models is, at its core, *closer to this course's labs than PPO is*: sample a group, score against the group mean, apply the score-function gradient. You are two modules away from having implemented its essence.

## Variance, felt numerically

CartPole, untrained: episodes last ~20 steps, returns ~20. A single lucky 60-step episode contributes gradient terms scaled 3× larger than everything else in the batch — one sample can dominate the update. This is why the lab's batch is 8 episodes, why whitening divides by the std, and why the learning curve still lurches. If you want one number to remember: REINFORCE's gradient variance grows roughly with episode length × reward scale², while TD's is one-step. The whole modern toolchain lives in that gap.
