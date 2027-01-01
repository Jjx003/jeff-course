# Rapid-Fire Answers

Say these in your own words. Each gives the mechanism first, then the cost.

**"Walk me through RLHF."**
> Pretrain, then SFT on instruction data. Train a reward model on preference pairs with a Bradley-Terry loss. Then optimize the policy with PPO against that reward, minus a KL penalty to the SFT reference. Four models: policy, value network, reward model, reference.

**"Why the KL penalty?"**
> The reward model is a proxy trained on a narrow set of responses. Without a constraint the policy finds outputs that score highly and are useless. The KL keeps it where the reward model still means something, and beta sets how hard it chases the proxy.

**"Why does DPO not need a reward model?"**
> The KL-regularized objective has a closed-form best policy: the reference times exp(reward / beta), normalized. Solve that for the reward and you get beta times the log-ratio of policy to reference, plus a constant for each prompt. The Bradley-Terry loss uses only reward differences, so the constant cancels. The model is its own reward model.

**"What does DPO give up?"**
> It is off-policy: it learns only from the responses in the dataset. It also controls only the gap between chosen and rejected, so both probabilities can fall while the loss improves. And it is sensitive to which model wrote the pairs.

**"PPO versus GRPO?"**
> GRPO removes the value network. It samples G responses per prompt and uses the group's mean as the baseline, dividing by the group's standard deviation. You save a model, but pay for G samples per prompt, and a group with identical rewards gives no signal.

**"Why does GRPO suit maths and code?"**
> A checker gives a 0/1 reward, so there is no learned proxy to exploit. The group mean is then the prompt's pass rate, so a correct answer counts for more on a harder problem.

**"What does RL add over SFT?"**
> SFT imitates, and treats every token of a good response as equally correct. RL optimizes a score. It can learn that a response is bad without being shown a better one, explore beyond the demonstrations, and use a signal for the whole response, which is often all you have for a chain of thought.

**"How would you detect reward hacking?"**
> Watch reward and KL together: reward climbing while KL grows fast is the warning sign. Compare with an independent measure on held-out prompts. And read samples, because a lot of hacking is obvious to a person and invisible in the metrics.

# Traps

- **Calling DPO "just simpler RLHF".** It starts from the same objective but learns from fixed data, which gives it different failure modes.
- **Forgetting to mask the prompt in SFT.** You would train the model to generate instructions.
- **Not knowing PPO uses four models.** That cost is what DPO and GRPO reduce.
- **Confusing the old policy with the reference.** The old policy wrote the current rollouts and sits in the clip ratio. The reference is the frozen anchor in the KL.
- **Claiming GRPO is strictly better.** It needs G samples per prompt and gets no signal from a uniform group.
- **Leaving out reward hacking.** Raise it yourself; it shows you have thought beyond the loss.

# Further Reading

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — InstructGPT, the standard RLHF pipeline.
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — work through the derivation by hand once.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — where GRPO was introduced.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — large-scale verifiable-reward RL for reasoning.
- [Illustrating Reinforcement Learning from Human Feedback](https://huggingface.co/blog/rlhf) — a short visual explanation.
- [Nathan Lambert's RLHF Book](https://rlhfbook.com/) — a fuller treatment of the whole area.
