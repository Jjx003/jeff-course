# RL for Language Models

Here is the observation the last third of this course rests on, and it deserves to be stated bluntly:

> **A language model is a policy.** The state is the token prefix. The action is the next token. Generating a response is running an episode. A score for the finished text is a reward that arrives at the end.

Nothing about that sentence is a metaphor. A transformer's output layer is a softmax over the vocabulary — the exact object $\pi_\theta(a \mid s)$ you trained on CartPole, with a context window where the four floats used to be. Every tool from modules 9–10 applies verbatim: log-probs, returns, baselines, the score-function gradient. The labs after this reading make you *feel* it by training an actual (tiny) language model with the actual (real) algorithms.

## Why RL at all? The lost-gradient problem

Pretraining is supervised: next-token prediction against real text, dense gradient at every position. But most things we *want* from a model — "be helpful," "this proof is correct," "the user preferred answer A" — are judgments about **whole outputs**, not per-token labels. There is no next-token loss for "the customer was satisfied."

Judgments about finished sequences are, structurally, **rewards**: scalar, sparse, arriving at the end of an episode. And sampling tokens is not differentiable, so you cannot backprop a final score through the generation process. That's not an engineering gap — it's the exact situation the log-derivative trick was built for. Module 9's derivation showed the environment's dynamics dropping out of the gradient. Here the "dynamics" are trivial (append the sampled token), and the scorer that judges the finished text never needs to be differentiated; both drop out. What stays is the sampling procedure itself, because that *is* the policy $\pi_\theta$: its log-probabilities are exactly the terms the gradient keeps. REINFORCE-family methods are how a final judgment becomes a per-token training signal.

## The RLHF pipeline

The system that turned base models into assistants (InstructGPT, 2022; the template most frontier chat models followed) is three stages:

![The RLHF pipeline drawn as a flow graph. Top row: internet text feeds pretraining into a base model, which SFT turns into the reference policy, which is copied to become the trainable policy. Below: human comparisons fit a reward model. The amber loop at bottom right cycles policy to sampled responses to reward-model scores into a PPO or GRPO update box maximizing reward minus beta times KL, whose gradient step feeds back into the policy; a dashed violet edge labeled KL leash connects the reference model into that update.](/courses/reinforcement-learning/12-rlhf-pipeline.svg)

1. **SFT** — supervised fine-tuning on demonstration conversations. Ordinary next-token training; produces the *reference policy* $\pi_{\text{ref}}$.
2. **Reward model** — collect human comparisons ("A is better than B") between model outputs, and train a network to predict the preference score. This is the *learned proxy* for human judgment — remember that word, proxy.
3. **RL** — generate responses with the current policy, score them with the reward model, and update with a policy-gradient method (classically PPO) on the objective:

$$
\mathbb{E}\left[\, r_{\text{RM}}(x, y) \;-\; \beta\, \mathrm{KL}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)\right]
$$

where $x$ is a prompt, $y$ the response the policy $\pi_\theta$ samples for it, $r_{\text{RM}}(x, y)$ the reward model's score for that response, and $\beta > 0$ a knob that sets how strongly drift away from the reference is penalized. The expectation runs over prompts and sampled responses.

> **Definition:** The **KL divergence** of a distribution $\pi$ from a distribution $q$ is $\mathrm{KL}(\pi \,\|\, q) = \mathbb{E}_{y \sim \pi}\left[\log \pi(y) - \log q(y)\right]$: the average extra log-probability $\pi$ assigns to its own samples compared with $q$. It is zero exactly when $\pi = q$ and positive otherwise, and it is not symmetric. With natural logs it is measured in **nats**.

That second term — the **KL penalty against the reference model** — is the load-bearing wall of the whole structure, and module 14 exists to show you why. Two reasons it's there:

- **The reward model is a proxy**, trained on limited comparisons. Unconstrained optimization against a proxy finds its blind spots — outputs the RM scores highly that humans would hate. This failure is *reward hacking*, it is not hypothetical, and you will reproduce it in miniature.
- **The policy's fluency lives in the reference.** Everything the model knows about writing came from pretraining. Drift too far and it forgets how to talk — degenerate, repetitive, weird text that happens to please the RM. The KL term is a leash tied to the model that still speaks English.

![Four bar charts of a twelve-token toy distribution at beta equals infinity, 1, 0.25, and 0.05. Black dots mark the reference probabilities in every panel. At large beta the bars barely move off the dots; as beta shrinks, probability drains toward a single red-highlighted token that the reference considers nearly impossible but the reward scores highest, until at beta 0.05 that token holds about three quarters of the mass.](/courses/reinforcement-learning/12-kl-tilt.svg)

The math behind that picture is exact, not illustrative: the optimum of reward-minus-$\beta$-KL is $\pi^* \propto \pi_{\text{ref}} \cdot e^{r/\beta}$ — the reference distribution reweighted by exponentiated reward (derived in module 14's Theory). $\beta$ is the price of distributional novelty, and the red token is every reward model's blind spot waiting to be found.

## The 2023–26 refinements, through the lens you now have

**DPO (Direct Preference Optimization)** collapses stages 2–3: skip the explicit reward model and derive a supervised-looking loss directly on preference pairs. The punchline is *where the RL went*: the DPO loss's implicit reward is $\beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ — the policy-to-reference log-ratio. That expression should look familiar: it's the drift term you'll implement by hand in module 14. The KL leash didn't disappear in DPO; it *became* the objective.

**GRPO (Group Relative Policy Optimization)** keeps explicit RL but deletes PPO's learned critic: sample a *group* of responses per prompt, score them, and use each response's reward minus the **group mean**, divided by the group's standard deviation, as its advantage. You have already implemented that advantage once: it is module 10's whitened batch baseline, with a group of responses to one prompt in place of a batch of episodes, and you will implement it again in module 13's char-LM lab. The rest of GRPO is PPO machinery kept intact: a clipped probability ratio so each batch can be reused for several updates, and a KL penalty to the reference added to the loss. GRPO powers the verifiable-reward training of modern reasoning models (math answers checked, code run against tests) — the setting where reward isn't even a learned proxy but an actual checker, and the group baseline handles the rest.

**RLVR** — RL from verifiable rewards — is that last setting named: when the reward is a test suite or a proof checker, stage 2 vanishes and reward hacking changes shape (models exploit the *checker's* gaps — deleting failing tests, special-casing inputs). Same failure, one level up. The lesson of module 14 does not retire; it relocates.

## What the labs will make concrete

Module 13: you train a character-level policy with REINFORCE against a programmatic reward and watch gibberish become structure — the whole pipeline, small enough to see. Module 14: you hand the optimizer a subtly wrong reward, watch it get ruthlessly exploited, then implement the KL penalty (the sequence's policy-to-reference log-ratio, averaged per letter) and watch it hold. After those two, papers in this area stop reading like incantations: you'll recognize the estimator, the baseline, and the leash in every one.
