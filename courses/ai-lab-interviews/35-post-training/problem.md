# Post-Training: SFT, RLHF, DPO, GRPO

A pretrained model continues text. Ask it "How do I boil an egg?" and it may reply with three more questions, because that is a plausible continuation. **Post-training** turns that model into one that answers, and then into one that answers well.

Interviewers use this topic to see whether you understand the methods or only their names. One idea organizes them:

> **Ask what each later method deletes.** PPO-based RLHF needs several models and a sampling loop. DPO deletes the reward model and the sampling loop. GRPO keeps the sampling but deletes the value network. For each, say what was removed and what that costs.

![A flow diagram of the RLHF pipeline — base model, SFT, reward model, PPO — with DPO and GRPO branching off, annotated with what each removes and where each is used.](/courses/ai-lab-interviews/posttraining-map.svg)

## The stages

| Stage | Training data | What the model learns |
|---|---|---|
| Pretraining | trillions of tokens of text | to continue text |
| SFT (supervised fine-tuning) | roughly 10k–1M instruction/response pairs | to respond in the style of an assistant |
| Reward modeling | pairs of responses, one marked better | to score a response |
| RL (PPO or GRPO) | prompts, plus a score for each sampled response | to produce responses that score well |

DPO goes from preference pairs straight to an improved model, skipping the last two rows. GRPO can use a learned reward model, or an automatic checker such as a unit test.

## Vocabulary

| Term | Meaning here |
|---|---|
| **policy**, $\pi$ | the language model being trained; $\pi(y \mid x)$ is the probability it gives response $y$ to prompt $x$ |
| **reward**, $r(x, y)$ | one number scoring a whole response |
| **reference**, $\pi_{ref}$ | a frozen copy of the starting model, usually the SFT model |
| **rollout** | a response sampled from the policy during training |
| **advantage**, $A$ | how much better a response did than expected |

## What RL adds over SFT

SFT shows the model a response and raises the probability of its tokens. It needs a good response to copy, and it treats every token in that response as equally correct.

RL lets the model write its own responses and scores them. So it can learn that a response is bad without being shown a better one, and it can find responses nobody demonstrated. The score can also apply to a whole response. That suits long reasoning, where "the final answer is right" is easy to check and "token 212 is right" is not.

## What gets asked

- Walk me through the RLHF pipeline.
- Why is a KL penalty to the reference model necessary?
- Derive DPO, or explain why it works without a reward model.
- PPO versus GRPO: what did GRPO remove, and why could it?
- What is reward hacking and how would you detect it?
- Why does RL with verifiable rewards work so well for maths and code?
- What does RL actually add over SFT?

The theory tab works a small numerical example before each main equation. Follow the numbers first; the symbols then describe something you have already seen.
