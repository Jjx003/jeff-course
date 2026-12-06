# Deeper: Derivations and the Family Tree

## The policy gradient theorem, before the refinement

The main page's derivation ends, before its last step, at the whole-episode form:

$$
\nabla_\theta J = \mathbb{E}_\tau\Bigl[\Bigl(\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Bigr) R(\tau)\Bigr].
$$

The environment's dynamics disappeared from the gradient without ever being known. That is the entire magic: you can climb the return of a black-box world. (For a continuous state space the sum over trajectories becomes an integral; nothing else changes.)

The last step, replacing $R(\tau)$ with $G_t$ in step $t$'s term, rests on one small lemma about the score. That lemma is also why baselines are free, so it comes first.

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

## Returns-to-go, from the same lemma

Take undiscounted returns, so $R(\tau) = r_1 + r_2 + \cdots$ and $G_t = r_{t+1} + r_{t+2} + \cdots$. Step $t$'s term differs between the two forms only by the rewards $r_1, \ldots, r_t$, the ones that arrived before action $a_t$ was taken. Each of those contributes zero in expectation.

> **Derivation (dropping past rewards):** Let $h_t = (s_0, a_0, r_1, \ldots, s_t)$ be the history up to state $s_t$. Every earlier reward $r_{k+1}$ with $k < t$ is fixed once $h_t$ is known, and $a_t$ is then drawn from $\pi_\theta(\cdot \mid s_t)$. Condition on $h_t$ first:
>
> $$
> \mathbb{E}\bigl[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, r_{k+1}\bigr]
> = \mathbb{E}_{h_t}\Bigl[\, r_{k+1}\; \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\bigl[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\bigr] \Bigr]
> = \mathbb{E}_{h_t}\bigl[\, r_{k+1} \cdot 0 \,\bigr] = 0.
> $$
>
> The inner expectation is the lemma above: to action $a_t$, a past reward is just an action-independent baseline. So subtracting $r_1 + \cdots + r_t$ from $R(\tau)$ in step $t$'s term, which leaves exactly $G_t$, changes nothing in expectation, and it removes those rewards' noise from the estimate.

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
| A2C | actor-critic with the *advantage* $A(s,a) = Q(s,a) - V(s)$ as the weight on each score, batched; the main page's $G_t - b$ is a one-sample estimate of exactly this when $b \approx V(s_t)$ |
| TRPO | constrain each update's KL to the previous policy (trust region) |
| PPO | same intent as TRPO via a cheap clipped ratio — the workhorse of RLHF |
| GRPO | drop the critic; advantage = each sample's reward whitened by the mean and std of a *group* of samples for the same prompt (the whitened batch baseline you implement in modules 10 and 13), kept inside PPO's clipped ratio, with the KL to the reference added to the loss |

Two names in the table arrive properly later. **KL** (the KL divergence) measures how far one probability distribution has moved from another; module 12 defines it. The **reference** is a frozen copy of the policy from before RL fine-tuning began, also from module 12. PPO's clipped ratio gets two sentences at the end of module 10's Theory and a full treatment in module 16.

Two things worth noticing. First, actor-critic methods are not a third paradigm — they are this module's estimator with module 6's machinery supplying the baseline. Second, the advantage estimate in the 2024-era GRPO used to train frontier reasoning models is *closer to this course's labs than PPO's is*: sample a group, whiten each reward against the group's mean and std, and weight every token's score by the result. No learned critic. The rest of GRPO is PPO machinery: a clipped probability ratio so a batch can be reused for several updates, a per-response average over tokens, and a KL penalty in the loss. Module 13's lab implements the advantage half.

## Variance, felt numerically

CartPole, untrained: episodes last ~20 steps, returns ~20. A single lucky 60-step episode contributes gradient terms scaled 3× larger than everything else in the batch — one sample can dominate the update. This is why the lab's batch is 8 episodes, why whitening divides by the std, and why the learning curve still lurches. If you want one scaling to remember: with undiscounted returns, an episode of length $T$ sums $T$ score terms, each weighted by a return as large as $T \cdot r$, so REINFORCE's gradient variance grows roughly like $T^3 r^2$. A TD target looks one step ahead, whatever the horizon. The whole modern toolchain lives in that gap.
