# Deeper: The RLVR Loop, Quantitatively

## GRPO at scale, next to your lab

The GRPO objective as introduced in DeepSeekMath (2024), with the parts labelled by where you built them — later recipes modify several of these terms, as the last section explains:

$$
\mathcal{J} = \mathbb{E}\Bigl[\tfrac{1}{G}\sum_{i=1}^{G} \tfrac{1}{|y_i|} \sum_t \min\bigl(\rho_{i,t} A_i,\ \operatorname{clip}(\rho_{i,t}, 1\pm\epsilon) A_i\bigr) \;-\; \beta\, \widehat{\mathrm{KL}}\Bigr]
$$

| Symbol | Where you built it |
|---|---|
| group of $G$ samples per prompt | module 13's batch of 32 generations |
| $A_i = (r_i - \bar{r}) / \sigma_r$ | module 13's whitened batch advantage, verbatim |
| advantage broadcast to every token $t$ | module 13's context-chain walk |
| ratio $\rho$ + clip | module 7's on-policy lesson, PPO's seatbelt (appendix 16) |
| $\beta\,\widehat{\mathrm{KL}}$ to a reference | module 14's leash; your lab folded a sequence-level log-ratio into the reward, where GRPO subtracts a per-token estimate in the loss |

> **Key idea:** There is no learned critic anywhere in that objective. PPO's value network — awkward to train when the "state" is a half-written proof — is replaced by the batch statistic you used in module 13, now computed per prompt: siblings on the same prompt are a cheap, direct estimate of "how hard was this one." A group is a per-prompt baseline, sample-expensive but bias-cheap, and sampling is what an LLM serving stack is already good at.

One honest subtlety: with a binary grader, a group that is all-correct or all-wrong has zero advantage spread — those prompts contribute nothing. Effective RLVR needs problems near the policy's competence edge, which is why data curation and difficulty filtering carry so much of the result in practice, and why several 2025 recipes anneal the problem mix as the model improves. Module 2's lesson in curriculum form: information lives where outcomes are still uncertain.

## Why sparse outcome rewards work better than module theory predicts

Three compounding reasons, each checkable against your labs:

1. **The baseline does the credit assignment across attempts.** With $G$ attempts per problem, advantage is relative-to-siblings — a far lower-variance signal than CartPole's whitening across unrelated episodes, because the "state" (the prompt) is literally identical within a group.
2. **Pretraining collapses the exploration problem.** Your module 13 policy had to *discover* `th` from uniform noise; a pretrained model already places nonzero probability on entire correct solutions. RL is reweighting an existing distribution, not searching a raw one — the closed form for the KL-regularized optimum, $\pi^* \propto \pi_{\text{ref}} e^{r/\beta}$, says exactly this: that optimum only reweights what the reference already contains.
3. **Sequence-level credit is less wrong than it looks** when errors are catastrophic: a wrong step usually dooms the outcome, so "tokens of failed attempts" and "tokens of the actual mistake" correlate strongly. Where they don't (a lucky wrong-then-right ramble), the noise averages out across groups — the same argument as module 13's shared-credit paragraph, with better constants.

## pass@k, and what training moves

> **Definition (pass@k):** the probability that at least one of $k$ independent samples solves the problem. pass@1 measures the policy's *mode*; pass@k for large $k$ measures its *support* — what it can do at all, given retries.

RLVR reliably lifts pass@1. The sharper question — argued through 2025 — is what happens to large-$k$ pass rates: concentration onto reinforced solution paths can *narrow the support*, so the base model with many samples sometimes matches or beats the RL model at pass@256 even while losing badly at pass@1. Whether RLVR ever adds genuinely new capability or "only" mines and sharpens what pretraining put in the support is a live research question (Yue et al. 2025 found base models overtaking RL models at large $k$; ProRL, 2025, reported the reverse after much longer RL training) — and notice it is your beta-sweep's diversity panel wearing a benchmark: the diversity metric, promoted to the central open problem of the field.

> **Pitfall:** Reading "RL doubled the benchmark" as "RL taught it new math." The honest decomposition is sharpening (mode moves onto existing correct paths), formatting (answers become extractable), and — the contested residue — capability. Distillation results cut the same way: if a small model can inherit most of the gain from SFT on the big model's traces, much of what RL bought was *finding* the traces.

## Process rewards, and verifying the verifier

A process reward model (PRM) scores intermediate steps, trained from human step-labels or from automated rollout credit (a step is good if completions from it succeed more often — note the recursion: Monte Carlo value estimation, module 6's table, reborn as a step-scorer). PRMs guide search well (best-of-$n$ over steps, tree search over reasoning) but training *against* them hard reruns module 14: a learned judge of step-quality is a proxy with a Goodhart surface, and "the steps look beautiful, the answer is wrong" is its `eeeeeeee`. Prominent published recipes (DeepSeek-R1 among them, which cited reward hacking as the reason) keep learned PRMs out of the RL reward and let verifiable outcomes carry the gradient, though some methods (PRIME, 2025) do train against process rewards — a division of labour worth recognizing as the leash principle applied to reward *architecture*.

## The KL term's changing role

Module 14 presented $\beta$ as non-negotiable. At the RLVR frontier it has become a tuning decision: with a ground-truth grader, the "proxy validity" reason for the leash weakens (the grader is not a *learned* proxy that drifts under optimization pressure, although, as the main article showed, its implementation can still be exploited), leaving the fluency/retention and entropy reasons — and several 2025 recipes shrink or drop the explicit KL term, managing drift instead with clipping, length control, and data mixing. This is not the leash being wrong; it is the two jobs you learned it does (module 12) coming apart once one of them is handled by ground truth. Being able to parse *which* job a given paper's ablation is talking about is exactly the literacy this course was for.
