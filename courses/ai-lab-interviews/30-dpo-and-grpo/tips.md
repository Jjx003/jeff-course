# Debugging Guide

**DPO loss does not start at 0.6931.** The policy and reference log-probabilities differ. Check that the reference is a frozen copy of the starting checkpoint, that both passes use the same mask, and that dropout is off.

**DPO loss is negative.** Impossible for `-logsigmoid`. You dropped the minus sign.

**DPO loss rises as the policy improves.** You wrote `logsigmoid(rejected - chosen)`. At the start this still gives $\ln 2$, so the first check will not catch it.

**DPO loss is `inf` or `nan`.** You used `log(sigmoid(x))`. For a large negative argument the sigmoid rounds to 0. Use `F.logsigmoid(x)`.

**GRPO advantages are all zero.** Either the group has identical rewards, which is normal, or you normalized over the wrong axis. Use `dim=-1`, within each prompt's group.

**Advantages are 1.29 and −0.77 instead of 1.21 and −0.72.** You divided by $G$ in the standard deviation. The script expects PyTorch's default, $G-1$.

**The clipped loss is 0.2 instead of −0.1.** You clipped `ratio * advantages`. Clip the ratio, then multiply.

**GRPO reward falls during training.** Check the sign first. The surrogate is maximized, so the loss is its negative.

**KL is negative.** You used the naive log-ratio. Use `exp(r) - r - 1` with `r = ref - policy`.

# Rapid-Fire Answers

**"What should the DPO loss be at step 0?"**
> Exactly `ln 2 = 0.6931`. The policy equals the reference, so both implicit rewards are zero and the model is indifferent. It is the quickest check on a DPO setup.

**"What is DPO's implicit reward?"**
> `beta * log(policy / reference)`. You get it by solving the KL-regularized optimum for the reward. The partition function drops out because the Bradley-Terry loss uses only reward differences.

**"Why do people say DPO drags log-probs down?"**
> The gradients on the two log-probabilities are equal and opposite, and the loss fixes only their gap. The responses share weights, so both can drift down while the loss improves. The loss curve hides it, so I would log both values.

**"What replaces the value network in GRPO?"**
> The group's own rewards. Sample G responses per prompt, subtract the group mean and divide by its standard deviation. With 0/1 rewards the mean is the pass rate, so the advantage is relative to the problem's difficulty.

**"What happens when a GRPO group has uniform rewards?"**
> Every advantage is zero, so the prompt gives no reward signal. Many prompts can land there, which is why difficulty curricula and pass-rate filtering matter.

**"Why the k3 KL estimator?"**
> The naive log-ratio is unbiased but noisy, and can be negative on a finite sample. `exp(r) - r - 1` has the same expected value and is never negative.

# Variations to Expect

- **"Remove the reference model."** ORPO adds an odds-ratio preference term to the SFT loss, so no reference is needed.
- **"Now implement IPO."** Replace the logsigmoid with a squared loss toward a target margin. Once the margin is reached the loss stops asking for more, which limits overfitting to clear-cut preferences.
- **"Now do KTO."** Use single thumbs-up/thumbs-down labels. Each response is compared with a reference point instead of a partner.
- **"Add length normalization."** Divide each log-probability by its token count. This counters length bias, but the result is no longer the log-probability used in the derivation.

# Further Reading

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — work through the derivation by hand once.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — GRPO, including the KL estimator.
- [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) — Schulman's short note on k3 and its alternatives.
- [TRL](https://github.com/huggingface/trl) — readable implementations of DPO, KTO, ORPO, PPO and GRPO.
