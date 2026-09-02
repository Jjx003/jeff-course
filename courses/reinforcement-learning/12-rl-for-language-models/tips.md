# How to Read This Before the Labs

**Translate constantly.** Every time you read an RLHF sentence, force it through the dictionary: response = episode, token = action, reward model = reward function, reference model = pretrained policy. If a claim stops making sense after translation, you've found either a real subtlety or sloppy writing — both worth noticing.

**Keep the three failure directions distinct.** (1) Reward hacking: the proxy is wrong and the optimizer finds where. (2) Drift/forgetting: the policy loses pretrained competence by moving too far. (3) Mode collapse: diversity dies as the policy concentrates on a few high-reward outputs. The KL leash addresses all three at once, which is why it's everywhere — but they are different diseases, and module 14's metrics let you watch each separately.

**Hold the DPO punchline.** The one-sentence version worth memorizing: *DPO's implicit reward is the policy-to-reference log-ratio.* You will implement that exact expression as the drift term in module 14 — when you do, pause and notice you're holding DPO's core in a five-line function.

# A Self-Test Before the Labs

1. In the token MDP, what is the state? Why are transitions deterministic?
2. Why can't a "customer satisfaction" score be trained with next-token cross-entropy?
3. What two distinct jobs does the KL-to-reference term do?
4. Write the per-sample KL estimate used in practice. When is it positive?
5. What replaces PPO's learned critic in GRPO — and where in your own labs have you already implemented it?

All five have one-line answers in the reading; the labs assume them.

# Further Reading

- Ouyang et al. (2022), "Training language models to follow instructions with human feedback" — the InstructGPT paper; the three-stage pipeline's canonical writeup.
- Rafailov et al. (2023), "Direct Preference Optimization" — read section 4 for the reward-cancellation trick after doing module 14.
- Shao et al. (2024), "DeepSeekMath" — where GRPO is introduced, in the verifiable-reward setting.
- Gao et al. (2022), "Scaling Laws for Reward Model Overoptimization" — reward hacking measured systematically; the curves are module 14's charts at scale.
