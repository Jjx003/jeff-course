# SFT

SFT is ordinary next-token training on instruction/response pairs, with one change: the loss counts **only the response tokens**.

| Token to predict | `What` | `is` | `2+2` | `?` | `4` | `<end>` |
|---|---|---|---|---|---|---|
| Part of | prompt | prompt | prompt | prompt | response | response |
| Loss mask | 0 | 0 | 0 | 0 | 1 | 1 |

The model still *reads* the prompt. It is just not graded on predicting it. The prediction of `4` is made at the position of `?`, so a mask that is off by one drops the first response token.

- **Masking the prompt.** Without it, you also train the model to write user instructions, which is not the job.
- **Packing versus padding.** Short examples can be padded to equal length, which wastes compute, or packed several to a sequence. Packing needs an attention mask that stops one example from attending to another.

**Key idea (SFT's ceiling):** SFT can only imitate. If the demonstrations are mediocre, nothing in the loss pushes the model beyond them.

# The Reward Model

People find it hard to score a response out of 10 consistently, but easier to say which of two is better. A reward model turns those comparisons into scores.

> **Worked example:** The model scores the preferred response 2 and the rejected one 1. The difference is $+1$. The sigmoid $\sigma(d) = 1/(1+e^{-d})$ turns a difference into a probability: $\sigma(1) = 0.73$. So the model gives 73% to the human's choice, and its loss is $-\log 0.73 = 0.31$. With the scores swapped, the difference is $-1$, the probability is 0.27 and the loss is $1.31$.

That is the **Bradley-Terry model**. Each example is a prompt $x$, a preferred ("winning") response $y_w$ and a rejected ("losing") one $y_l$:

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$$

$$\mathcal{L}_{RM} = -\mathbb{E}\big[\log\sigma\big(r(x,y_w)-r(x,y_l)\big)\big]$$

Read $\succ$ as "is preferred to". $\mathbb{E}$ means average, here over the preference pairs; in code it is `.mean()`. The minus sign turns "make this probability large" into a loss to minimize.

The reward model is usually the SFT model with its vocabulary output replaced by a layer that outputs one number.

**Gotcha:** Scores of 2 and 1 give the same loss as 102 and 101. The reward is only determined **up to a shift** that is constant for each prompt. DPO depends on this.

# RLHF with PPO

## The objective

We want responses with high reward, without moving far from the reference model:

$$\max_{\pi}\ \mathbb{E}_{x\sim D,\,y\sim\pi}\big[r(x,y)\big] - \beta\,\mathrm{KL}\big(\pi \,\|\, \pi_{ref}\big)$$

The subscript on $\mathbb{E}$ says what to average over: draw a prompt $x$ from the dataset $D$, then sample a response $y$ from the current policy. KL measures how far the policy has moved:

$$\mathrm{KL}(\pi\,\|\,\pi_{ref}) = \mathbb{E}_{y\sim\pi}\left[\log\frac{\pi(y|x)}{\pi_{ref}(y|x)}\right]$$

It is 0 when the two models agree and positive otherwise. $\beta$ is the price per unit of movement.

> **Worked example:** Suppose a prompt has only two possible responses. A has reward 1 and B has reward 0. The reference gives each probability 0.5, and $\beta = 1$.
>
> | Policy (A, B) | Average reward | KL | Reward − KL |
> |---|---|---|---|
> | 0.5, 0.5 (no change) | 0.50 | 0 | 0.50 |
> | 0.73, 0.27 | 0.73 | 0.11 | **0.62** |
> | 1, 0 (always A) | 1.00 | 0.69 | 0.31 |
>
> The best policy favours A but does not go all the way. Keep the middle row in mind: DPO starts from it.

## Why the KL term is there

The reward model is an imperfect stand-in for what people want, and it was trained on a limited range of responses. Optimize against it freely and the policy finds outputs that score well and are bad. A typical case is answers that grow ever longer and more agreeable because raters mildly preferred longer, agreeable answers.

The KL penalty keeps the policy near responses like those the reward model was trained on. A small $\beta$ pursues the reward hard; a large $\beta$ stays close to the reference.

## What PPO keeps in memory

| Model | Job | Trained during RL? |
|---|---|---|
| Policy | writes responses | yes |
| Value network (critic) | predicts the expected reward | yes |
| Reward model | scores responses | no |
| Reference | anchors the KL term | no |

If all four are similar in size, that is about 4x the policy's weights, plus gradients and optimizer state for the two being trained. PPO also adds a sampling loop and several settings to tune.

## Advantage: better than expected

A reward of 1 on a prompt the model nearly always solves tells you little. On a hard prompt it tells you a lot. So RL compares the result with a **baseline**, the expected result.

If the critic predicts 0.3 and the response earns 1, the advantage is $A = 1 - 0.3 = +0.7$: make this more likely. If it earns 0, $A = -0.3$: make it less likely. Subtracting a baseline keeps the average update the same and makes it less noisy.

PPO computes an advantage at each token $t$. It uses **GAE**, which blends short-range and long-range estimates; its parameter $\lambda$ sets the blend.

## The clipped objective

Sampling is expensive, so PPO takes several gradient steps on each batch of rollouts. After the first step, the policy differs from the one that wrote them. PPO tracks this with a ratio.

> **Worked example:** When a token was sampled, the policy gave it probability 0.20. Now it gives 0.30. The ratio is $\rho = 0.30/0.20 = 1.5$. With $A = 2$, the plain objective is $1.5 \times 2 = 3.0$. PPO limits the ratio to $[0.8, 1.2]$, so this token counts for only $1.2 \times 2 = 2.4$. Raising its probability further gains nothing, so it stops pushing.

$$J^{CLIP} = \mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)A_t\big)\Big], \qquad \rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)}$$

For a language model, the state $s_t$ is the text so far and the action $a_t$ is the next token. $\pi_\theta$ is the current policy with weights $\theta$, $\pi_{old}$ is the policy that wrote the rollouts, and $\epsilon$ is often 0.2. $J$ is **maximized**; code minimizes $-J$.

`min` takes the less favourable of the two values. With $\epsilon = 0.2$:

| $A$ | $\rho$ | $\rho A$ | clipped | `min` | Still pushes? |
|---|---|---|---|---|---|
| $+1$ | 1.5 | 1.5 | 1.2 | 1.2 | no, already raised enough |
| $+1$ | 0.5 | 0.5 | 0.8 | 0.5 | yes, raise it |
| $-1$ | 0.5 | $-0.5$ | $-0.8$ | $-0.8$ | no, already lowered enough |
| $-1$ | 1.5 | $-1.5$ | $-1.2$ | $-1.5$ | yes, lower it |

Clipping removes the incentive to keep moving in the helpful direction, which makes reusing rollouts safer. It is not a hard limit on how far the policy moves. In the last row, a bad token became *more* likely and the full penalty applies. That penalty grows without bound as $\rho$ grows; Dual-Clip PPO adds a limit there.

**Gotcha:** $\pi_{old}$ and $\pi_{ref}$ are different. The old policy is refreshed with every batch of rollouts and is used in the ratio. The reference stays frozen and is used in the KL.

# DPO

DPO starts from the same KL-regularized objective and removes the reward model by algebra.

## Step 1: the best policy has a formula

Return to the two-response example, with rewards 1 and 0 and $\beta = 1$. Multiply each reference probability by $e^{r/\beta}$, then rescale to sum to 1:

| Response | Reference | $e^{r/\beta}$ | Product | Divide by 1.859 |
|---|---|---|---|---|
| A | 0.5 | 2.718 | 1.359 | **0.731** |
| B | 0.5 | 1 | 0.5 | **0.269** |

That is the best row of the earlier table. In general:

$$\pi^*(y|x) = \frac{1}{Z(x)}\pi_{ref}(y|x)\exp\!\left(\frac{1}{\beta}r(x,y)\right)$$

$\pi^*$ is the optimal policy. $Z(x)$, the **partition function**, is the rescaling total (1.859 here). For a real model it is a sum over every possible response, so you cannot compute it.

Why this shape? At the optimum, shifting a little probability from one response to another must gain nothing. That forces $r - \beta\log(\pi^*/\pi_{ref})$, reward minus price, to be equal for every response. Solving for $\pi^*$ gives the formula.

## Step 2: run it backwards

Solve the same equation for the reward:

$$r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta\log Z(x)$$

Check it: for A, $\log(0.731/0.5) + \log 1.859 = 0.38 + 0.62 = 1$. For B, $-0.62 + 0.62 = 0$. Both rewards come back.

## Step 3: subtract, and $Z$ disappears

The reward-model loss uses only the difference between two rewards for the same prompt. Both contain the same $\beta\log Z(x)$, so it cancels: $0.38 - (-0.62) = 1$, with no $Z$ needed. Put that difference into the Bradley-Terry loss, with the policy being trained, $\pi_\theta$, in place of $\pi^*$:

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)\right]$$

In words: make the preferred response gain more probability, relative to the reference, than the rejected one. The average is over a fixed set of preference pairs, and nothing is sampled.

**Key idea:** *The language model is secretly its own reward model.* Its log-ratio to the reference acts as a reward, so you can train on preference pairs with a simple classification loss.

## What it buys and what it costs

**Buys:** no reward model, no value network, no sampling loop. Each step runs the policy and the frozen reference on fixed pairs, so it is much cheaper and usually more stable than PPO.

**Costs:**

- **It is off-policy.** It learns only from responses already in the dataset, not from what the current model would write. It gets no feedback on new responses.
- **Only the gap is controlled.** The loss wants chosen minus rejected to grow. If the chosen log-probability falls by 2 and the rejected by 5, the loss improves even though the good response became less likely. This often happens in practice, and the loss curve does not show it.
- **It depends on who wrote the pairs.** Responses from a different model can be unlike anything your policy would write, and training pulls it toward that model's style.

**Variants:** IPO uses a squared loss toward a target margin, which reduces overfitting to clear-cut preferences. KTO learns from single thumbs-up/thumbs-down labels instead of pairs. ORPO adds a preference term to SFT, so it needs no reference model.

# GRPO

Group Relative Policy Optimization removes the **value network**. PPO's critic exists to supply a baseline. GRPO gets one by sampling a **group** of $G$ responses to the same prompt and comparing them with each other.

> **Worked example:** Four responses to one maths problem earn rewards `[1, 0, 0, 0]`. The mean is 0.25 and the standard deviation is 0.5. The advantages are $(1-0.25)/0.5 = 1.5$ for the correct one and $(0-0.25)/0.5 = -0.5$ for each of the others. They sum to zero: one response is pushed up, three are pushed down.

$$A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$$

Those advantages go into PPO's clipped objective, averaged over the group:

$$J_{GRPO} = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\min\big(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)A_i\big) - \beta\,\mathrm{KL}(\pi_\theta\|\pi_{ref})\right]$$

The outer average is over prompts; $i$ counts responses within one group. This treats each response as one unit, as module 36 does. The paper applies the ratio per token, giving every token in response $i$ the same $A_i$.

**Pitfall:** This objective is **maximized**. Code returns its negative. Get that sign wrong and the model trains toward its worst answers.

**Why it suits maths and code.** A checker can say whether the answer matches or the tests pass, so no learned reward model is needed. With 0/1 rewards the group mean is the **pass rate** for that prompt. A correct answer to a hard problem then gets a larger advantage than a correct answer to an easy one.

**Trade-offs:**

- You generate $G$ responses per prompt, typically 8–64.
- If all $G$ rewards are equal, every advantage is zero and the prompt gives no reward signal. Prompts that are always solved or never solved are wasted, so difficulty selection matters.

**A current critique.** With 0/1 rewards, the standard deviation is smallest when nearly all or nearly none succeed. Dividing by a small number enlarges the advantages on those prompts. In a group of eight, the scaling is 3.0x with one correct answer and 2.0x with four. Dr. GRPO drops the division and keeps the mean baseline.

![Two panels. Left: advantage on a correct response against the number of correct responses in a group of eight, with the std-normalized curve rising steeply at one correct and the mean-only curve staying low and flat. Right: gradient weight relative to mean-only, peaking at 3.0x for the one-of-eight and seven-of-eight groups and bottoming at 2.0x at four of eight.](/courses/ai-lab-interviews/grpo-advantage.svg)

(The figure divides by $G$ when computing the standard deviation. PyTorch's `std` divides by $G-1$, so its values differ slightly; the pattern is the same.)

# Reward Hacking

**Definition (reward hacking):** The policy raises the score without doing what the score was meant to measure.

- **Length:** longer responses score higher, so responses grow.
- **Sycophancy:** agreeing with the user scores well.
- **Format:** the reward model overvalues bullet points, headers or hedging.
- **Code:** the policy special-cases the test inputs, or writes tests that always pass.

**Detection.** Plot reward and KL from the reference together. Reward rising while KL grows fast is a warning, not proof. Then score held-out prompts with something other than the training reward, such as human raters or a separate checker: if the reward rises and that does not, the policy is hacking. And read samples. Padding or hard-coded answers are often obvious to a reader and invisible in the metrics.

**Mitigation.** Use the KL penalty. Combine several reward models. Retrain the reward model on fresh responses from the current policy. Prefer verifiable rewards where the domain allows, and remember that a checker can be gamed too if its tests are weak.

# Where the Field Is

**Verifiable-reward RL.** Maths, code and formal proofs can be checked automatically, which allows large-scale RL without a learned reward model. It has driven much of the recent progress in reasoning models.

**AI feedback.** RLAIF replaces human preference labels with a model's. In Constitutional AI, a model critiques and revises responses against a written set of principles. This produces far more labels than people can, but the labelling model's blind spots pass to the policy.

**Inference-time compute.** Instead of improving the weights, spend more at generation time: longer reasoning, several samples with the best one picked, or search. Training cost stays fixed while serving cost rises, and accuracy follows its own scaling curve.

**Process versus outcome supervision.** Outcome supervision scores only the final answer. Process supervision scores each step, so it gives denser signal and does not reward a wrong argument that reaches the right answer by luck. Step labels cost much more.
