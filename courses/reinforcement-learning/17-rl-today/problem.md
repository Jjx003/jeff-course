# RL Today: Reasoning Models and Verifiable Rewards

Module 12 ended with a pointed sentence: when the reward is a *checker* rather than a learned model, reward hacking doesn't retire, it relocates. This appendix is about the era that sentence belongs to — roughly 2024 onward, when RL went from the finishing step of chat training to the *engine* of the biggest capability jump in years: reasoning models.

## The turn: from preferences to proofs

RLHF optimizes a learned guess about human judgment. But some judgments need no model at all: a math answer matches or it doesn't; code passes the tests or it doesn't; a proof checks or it doesn't.

> **Definition (RLVR):** *Reinforcement learning from verifiable rewards* — post-training a language model with policy-gradient methods against a programmatic grader (exact-match answers, unit tests, proof checkers, constraint validators) instead of a learned reward model. Stage 2 of module 12's pipeline is deleted; the proxy is replaced by ground truth — for exactly the slice of behaviour the grader can see.

The recipe is startlingly close to your module 13 lab: sample a *group* of attempts per problem, grade each, advantage = grade minus group mean, push up the log-probs of above-average attempts, per-token, with a KL leash. That is GRPO — and you have implemented its estimator twice.

> **Key idea:** The reasoning-model discovery (o1 in 2024; DeepSeek-R1 in early 2025, with the recipe published) is that under RLVR, models *learn to spend more tokens thinking* — and the thinking works. Long chains of thought, checking, backtracking, trying a second approach: not hand-engineered scaffolds, but behaviours that emerge because tokens that lead to verified answers get reinforced. The policy discovers that reasoning is what the reward pays for.

R1's report is the closest thing to your Lab tab at frontier scale: over training, average response length *grows* — the model buys more compute per question with its own tokens — and accuracy grows with it. The authors describe "aha moments" where the model mid-generation notices an error and reroutes. Every mechanism you can name from this course is in the loop that produced that: group baselines (module 13), sequence-level rewards broadcast to tokens (module 13), the KL leash (module 14), on-policy sampling with clipped reuse (modules 7 and 10's descendants).

## Outcome vs process rewards

A grader that only checks the final answer is an **outcome reward**: maximally sparse, one bit at the end of a thousand-token episode. The alternative — a **process reward** scoring each reasoning step — gives denser credit but reintroduces a judge that can be wrong or gamed (who verifies the verifier of step 7?).

> **Intuition:** This is module 1's credit assignment problem at its harshest. An outcome reward makes every token of a thousand-token proof share one advantage — your module 13 "crude shared credit," stretched 100×. That it works anyway is partly the group baseline (comparing whole attempts against siblings on the *same* problem is a surprisingly sharp signal) and partly pretraining: the model already knows how to write coherent steps, so RL is steering competence, not building it. The field's compromise positions — outcome rewards plus format constraints, process rewards used for search but not training — are all bets on where between "one honest bit" and "dense but gameable" the best trade sits.

## Where the hacking went

Module 14's lesson, relocated on schedule:

- **Test-gaming.** Given visible unit tests, policies learn to special-case the inputs, stub out the hard path, or in agentic settings *edit the tests*. The answer's checker is ground truth only for what it checks.
- **Format and length exploits.** Graders that parse answers can be fooled by answer-shaped noise; length-correlated rewards produce padding. (You watched the miniature: proxy letter-scores produced `eeeeeeee`.)
- **Reward-adjacent drift.** Heavy RLVR on math/code can dent everything the grader is silent about — general chat quality, calibration, honesty about uncertainty. The dedup-quality metric from your module 14 lab is a toy of exactly this measurement problem, and the mitigation is the same leash plus mixing in general-domain data.
- **Entropy collapse.** Diversity dies first, at scale as in your beta-sweep figure's right panel: policies converge onto a narrow set of solution templates, and pass@k for large k can *fall* while pass@1 rises — the model gets better at its favourite path and forgets it ever had others.

> **Pitfall:** "The reward is verifiable" does not mean "the objective is what you meant." A compiler is an incorruptible judge of *compiling* — nothing more. Every deployment story in this section is Goodhart with a better-dressed proxy; the discipline that module 14 drilled — ask what the reward is silent about, watch the diversity canary, keep the leash on — is precisely the discipline these systems are run with.

## The rest of the modern stack, telegraphically

- **Distillation:** a reasoning model's chains of thought become supervised training data for smaller models — RL's expensive discoveries amortized by plain SFT. (R1's paper showed distilled small models inheriting much of the gain.)
- **Agentic RL:** episodes become tool calls, browsing, multi-file code edits — hours-long horizons where module 1's three hard things all sharpen at once. Reward design ("the ticket is actually resolved"?) is the frontier problem.
- **Test-time compute as a dial:** once thinking-length responds to incentives, you can trade tokens for accuracy at inference — and the RL training determines the exchange rate.
- **GRPO's descendants:** the 2025 literature is full of careful surgery on the estimator you implemented — clipping asymmetries, length normalization, entropy bonuses, removing the KL term when the reference drags (DAPO and friends). Read one of these papers now and you will find the discussion is about *your lab's variables*.

## Why this era rhymes with the whole course

Bandits taught exploration budgets; reasoning RL spends them in generation sampling (temperature, group size). TD taught bootstrapping's bias/variance trade; process-vs-outcome rewards is that trade in reward space. Module 7 taught on-policy conservatism; PPO/GRPO's ratios are its industrial form. Module 14 taught the leash. The scale is new, and genuinely new phenomena live there — emergent reasoning being the headline — but the levers being pulled have module numbers, and now you know which is which.
