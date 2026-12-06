# Debugging Guide

**`logprob of a forced sequence is ~0: False`.** The rigged table makes one letter's probability ≈ 1, so eight of them sum to ≈ 0 log-prob. If you got a large negative number, you're summing probabilities instead of log-probabilities, or your context chain has the off-by-one (row `a` instead of `a + 1` — same bug as module 13, same fix).

**`zero drift means the proxy comes back untouched: False`.** With `logits == REF_LOGITS` the two log-probs are identical and the penalty must vanish *exactly*. If it doesn't, you're computing the reference log-prob with the *current* logits somewhere, or the penalty term survived as `-beta * 0 / LENGTH` plus a stray constant. Print both log-probs for one sequence; they should be equal to the last bit.

**`drift is priced per letter, over the whole chain: False`.** The harness scores the string `therease` under a uniform policy, where every 8-letter string has log-prob $-8 \ln 26$, and compares your shaped reward with the value it computes itself. Three bugs fail it, and each also looks different in training:

- **Sign flipped** — you're *paying* the policy to leave the reference. Phase B ends up where phase A did: proxy 0.96, quality 0.21, only 4 distinct samples out of 64, and the quality check fails too. The penalty must subtract when `log π > log π_ref`.
- **Not divided by `LENGTH`** — the penalty is 8× the intended scale, so β is effectively 1.6. Phase B barely moves: proxy 0.52 against the reference's 0.46, quality 0.48, all 64 samples distinct. That scrapes past every phase check (the proxy threshold is 0.51), which is why this unit check exists.
- **Only part of the chain priced** (for example, only the BOS row's log-ratio) — the policy drifts freely through the unpriced letters. Phase B hacks almost as badly as phase A: proxy 0.94, quality 0.20, 15 distinct, and the quality check fails.

# Reading the Lab Tab Like an Exam

1. In phase A, find the iteration where proxy and quality *decouple* (quality holding level while the proxy creeps up → moving sharply apart; around iteration 40 in the reference run). What is the sample feed doing right there?
2. The pinned early samples are the reference's output. Compare their letter mix against phase B's final samples: can you *see* the extra `e`s and `t`s in strings that still look English-ish? That visible-but-bounded shift is literally what β bought.
3. After running the β = 0.01 / 0.2 / 5.0 experiment: sketch proxy-vs-β and quality-vs-β from your three points. You have just reproduced the overoptimization tradeoff curve from the scaling-laws-for-RM paper, with a table of logits.

# What to Say in an Interview

This module is the answer to two standard questions. "What is reward hacking?":

> "Optimizing a proxy hard enough that it decouples from the goal it stood for. I've watched it happen mechanically: a letter-frequency proxy for English-ness, optimized with REINFORCE, converges to 'teeeeeee', one letter from the proxy's argmax — proxy nearly maxed, quality halved, diversity dead."

And "why do RLHF pipelines have a KL term?":

> "It prices distributional drift from the reference model. The proxy reward was only validated near the reference distribution, so KL measures how far you've left the warranty zone — and the closed-form optimum, reference times exp(reward over beta), shows beta interpolating between frozen and unleashed. DPO bakes the same log-ratio in as its implicit reward."

# Further Reading

- Gao, Schulman, Hilton (2022), "Scaling Laws for Reward Model Overoptimization" — your three-β sketch, done at scale with a large "gold" reward model standing in for humans and proxy reward models of many sizes.
- Rafailov et al. (2023), "Direct Preference Optimization," section 4 — watch your drift term become their equation (5).
- Krakovna et al., "Specification gaming: the flip side of AI ingenuity" (DeepMind blog) — the great catalogue of reward hacks in the wild, from boat-race loops to pancake-flipping robots.
