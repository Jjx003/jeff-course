# From Logits to One Number per Response

Both losses need $\log\pi(y|x)$, the log-probability of a whole response. A language model gives probabilities one token at a time. Multiply those to get the response's probability, or add their logs.

> **Worked example:** A response has two tokens, with probabilities 0.5 and 0.25. Together: $0.5 \times 0.25 = 0.125$. In logs: $-0.693 + (-1.386) = -2.079 = \log 0.125$. For hundreds of tokens the product would underflow to 0, and the sum is safe.

Probabilities are at most 1, so log-probabilities are at most 0. "Higher" means closer to zero.

```python
logp = F.log_softmax(logits, dim=-1)                     # (B, S, V)
token_logp = logp.gather(-1, labels.unsqueeze(-1))       # (B, S, 1): pick the label's entry
token_logp = token_logp.squeeze(-1)                      # (B, S)
if mask is not None:
    token_logp = token_logp * mask                       # zero out prompt and padding
return token_logp.sum(dim=-1)                            # (B,)
```

`gather` needs the index to have as many axes as the data, hence `unsqueeze` before it and `squeeze` after.

# The DPO Loss

## What it replaces

PPO-style RLHF uses four models, a sampling loop and an RL algorithm. Module 35 showed that the KL-regularized objective has a best policy with a known formula, and that solving it for the reward gives

$$r(x,y) = \beta\log\frac{\pi(y|x)}{\pi_{ref}(y|x)} + \text{a constant for this prompt}$$

The preference loss uses only the difference of two rewards for one prompt, so the constant cancels. What remains is supervised learning on preference pairs, using the policy and a frozen reference.

## One pair by hand

Use $\beta = 0.1$:

| | Policy log-prob | Reference log-prob | Difference | Times $\beta$ |
|---|---|---|---|---|
| Chosen | $-9$ | $-10$ | $+1$ | $+0.1$ |
| Rejected | $-12$ | $-11$ | $-1$ | $-0.1$ |

The policy makes the chosen response more likely than the reference did, and the rejected one less likely. The last column holds the **implicit rewards**. Their gap is $\Delta = 0.1 - (-0.1) = 0.2$, so the loss is $-\log\sigma(0.2) = 0.598$. That is below the starting value of 0.693, as it should be. The script prints this number.

## The equation

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)\right]$$

| Symbol | In the code |
|---|---|
| $\pi_\theta$, $\pi_{ref}$ | the policy being trained, the frozen reference |
| $y_w$, $y_l$ | the chosen ("winning") and rejected ("losing") responses |
| $\log(\pi_\theta/\pi_{ref})$ | `policy_logps - ref_logps`, since the log of a ratio is a difference |
| $\sigma$ | sigmoid: turns the gap into the probability that chosen beats rejected |
| $\mathbb{E}$ | `.mean()` over the pairs in the batch |

```python
chosen_reward   = beta * (policy_chosen_logps  - ref_chosen_logps)     # (B,)
rejected_reward = beta * (policy_rejected_logps - ref_rejected_logps)  # (B,)
loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()           # scalar
```

Use `F.logsigmoid`, not `torch.log(torch.sigmoid(...))`. For a very negative gap the sigmoid rounds to 0 and its log is $-\infty$. The combined function avoids this, as in module 28.

**What $\beta$ does:** it is the price of moving away from the reference. With a small $\beta$, a log-probability change produces only a small implicit reward, so the policy must move further to satisfy the loss.

## Properties you can test

**$\ln 2$ at the start.** When $\pi_\theta = \pi_{ref}$, both implicit rewards are 0, $\sigma(0) = 0.5$, and $-\log 0.5 = 0.6931$. A run that starts elsewhere usually has the wrong reference checkpoint, different masks in the two passes, or dropout left on.

**Shift invariance.** Add 5 to both policy log-probabilities. Both implicit rewards rise by $5\beta$ and the gap is unchanged, so the loss is too. $\beta\log Z(x)$ cancels the same way.

**Equal and opposite gradients.** For one pair, let $\Delta$ be the gap between implicit rewards:

- gradient on the chosen log-probability: $-\beta\,\sigma(-\Delta)$
- gradient on the rejected log-probability: $+\beta\,\sigma(-\Delta)$

With $\Delta = 0.2$ these are $-0.045$ and $+0.045$. Gradient *descent* moves against the sign, so chosen rises and rejected falls. (Averaging over a batch divides each by $B$.) As $\Delta$ grows, $\sigma(-\Delta)$ shrinks, so pairs the model already ranks well matter less.

**Pitfall:** Nothing in the loss fixes the *absolute* log-probabilities. In a real model the two responses share weights, so an update to one affects the other. Starting from $-10$ and $-11$, moving to $-12$ and $-16$ widens the gap from 1 to 5 and lowers the loss, though the chosen response became less likely. Log both values during training, not only the loss.

## The prompt mask

Sum only over **response** tokens.

**Gotcha:** The usual reason given is wrong for DPO. Chosen and rejected share a prompt, so its log-probability appears in both and **cancels**. The mask still matters, for three reasons. SFT has no second term to cancel the prompt. If you divide by length, a common variation, prompt tokens distort the divisor. And using the same mask for policy and reference keeps the $\ln 2$ check meaningful.

# The GRPO Loss

## Advantages

Sample $G$ responses to a prompt, score each, and compare them with each other. The script's group of eight has three correct answers:

| | Value |
|---|---|
| Rewards | `[1, 0, 0, 1, 1, 0, 0, 0]` |
| Mean (the pass rate) | 0.375 |
| Standard deviation (dividing by $G-1$) | 0.518 |
| Advantage if correct | $(1 - 0.375)/0.518 = +1.21$ |
| Advantage if wrong | $(0 - 0.375)/0.518 = -0.72$ |

$$A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G) + \epsilon_{std}}$$

$r_i$ is the reward of response $i$. $\epsilon_{std}$, `eps=1e-8` in the code, only prevents division by zero; it is not the clipping $\epsilon$ below.

`rewards` has shape `(n_prompts, group_size)`, so take the mean and standard deviation over `dim=-1`, the responses. With `keepdim=True` they have shape `(n_prompts, 1)` and broadcast across each row. Normalizing over the whole batch would compare answers to different questions.

**Pitfall (uniform groups):** If all $G$ rewards are equal, every $r_i - \mathrm{mean}$ is 0 and the prompt gives no reward signal. In a real run many prompts can be like this, so teams filter by observed pass rate or schedule difficulty.

**Aside (the standard deviation is contested):** It is small when nearly all or nearly none of the answers are right, so dividing by it gives those prompts extra weight. Dr. GRPO (2025) keeps the mean and drops the division. It also fixes a length bias in how the original loss averages over tokens. This is the answer to "what is wrong with GRPO's advantage?"

## The clipped surrogate

A **surrogate** is a stand-in objective that is easy to differentiate. This one multiplies each advantage by how much the policy has moved since it wrote the response:

$$\rho_i = \frac{\pi_\theta(y_i|x)}{\pi_{old}(y_i|x)} = \exp(\log\pi_\theta - \log\pi_{old})$$

$\rho = 1$ means no change and $\rho = 2$ means twice as likely. $\pi_{old}$ is the policy that sampled the responses, not the reference.

> **Worked example (from the script):** The advantages are `[2, -1, 1, -2]` and $\epsilon = 0.2$. The first response's log-probability rises by 2, so $\rho = e^2 = 7.39$; the other ratios are 1. Unclipped, it would contribute $7.39 \times 2 = 14.8$. Clipped, it contributes $1.2 \times 2 = 2.4$. The mean is $(2.4 - 1 + 1 - 2)/4 = 0.1$, so the loss is $-0.1$.

$$\mathcal{L} = -\mathbb{E}\left[\min\big(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)A_i\big)\right] + \beta\,\mathrm{KL}$$

Clip the **ratio**, then multiply by $A$. Clipping the product $\rho A$ would give 1.2 here instead of 2.4.

`min` keeps the more pessimistic value:

- **Good response, ratio above $1+\epsilon$:** the gain is capped. The value is constant, so its gradient is zero and it stops pushing.
- **Bad response, ratio below $1-\epsilon$:** it has already been pushed down enough, and the gradient is zero again.
- **Bad response, ratio above 1:** `min` keeps the full penalty. With $A = -1$ and $\rho = 100$ it contributes $-100$. The policy made a bad answer more likely, and the objective pushes back hard. Dual-Clip PPO limits this penalty.

**Pitfall:** The surrogate is **maximized** and optimizers **minimize**, so return `-(surrogate - beta * kl)`. Inside the brackets KL is subtracted from the objective; after negation it is added to the loss.

**Gotcha:** At the first step all ratios are 1 and the advantages average to 0, so the loss is 0. Its gradient is not. A flat or noisy GRPO loss curve is normal; watch the reward.

This exercise uses one log-probability per response. Real implementations usually compute the ratio and KL per token and then average.

## The KL estimator

True KL is an average over every possible response. In practice you average over the few you sampled. The direct estimate averages $\log\pi_\theta - \log\pi_{ref}$, and it can come out negative by chance even though true KL never is.

GRPO uses the **k3** estimator instead:

$$\mathrm{KL}_{k3} = \mathbb{E}\big[e^{r} - r - 1\big], \qquad r = \log\pi_{ref} - \log\pi_\theta$$

Here $r$ is a log-ratio, **not a reward**. Compare the two per sample:

| $r$ | Naive, $-r$ | k3, $e^r - r - 1$ |
|---|---|---|
| $0$ | 0 | 0 |
| $+0.5$ (reference higher) | $-0.5$ | $0.149$ |
| $-0.5$ (policy higher) | $+0.5$ | $0.107$ |

**Why it is never negative:** the curve $e^r$ lies on or above the line $1 + r$, touching it only at $r = 0$.

**Why it is still unbiased:** for responses sampled from $\pi_\theta$, the average of $e^r = \pi_{ref}/\pi_\theta$ is exactly 1. So $e^r - 1$ averages to zero, and adding it to $-r$ changes individual samples but not the expected value. It also usually reduces the noise when the two models are close. (Rollouts come from $\pi_{old}$, so after a few updates this is approximate.)

A negative estimate would reward the policy for that batch's apparent closeness to the reference, which is just sampling noise. The script checks that k3 is zero at equality and positive on both sides.
