# Debugging Guide

**`sampling follows the logits: False`.** Your context chain is off by one. After sampling letter index `a`, the next context row is `a + 1` — row 0 belongs to BOS alone. Using row `a` shifts every conditional by one letter and the rigged-table check catches it immediately.

**`above-baseline sequences push their logits up: False`.** Either the sign is flipped (`p - onehot`), or you indexed the update into the *sampled letter's* row instead of the *context* row. The gradient explains what to do in a situation; the situation is the row you were in when you chose.

**Mean reward flatlines around 0.15 forever.** Advantages aren't whitened — with rewards spanning 0.1 to 0.2, raw `r - baseline` advantages are ±0.05 and the effective learning rate is microscopic. Divide by the std. (This exact bug cost the reference implementation its first run too.)

**Reward climbs then the run crashes with NaN.** Your softmax isn't the provided stable one — at late-training logit gaps of 15+, a raw `np.exp` overflows. Use `softmax()` from the provided section rather than re-rolling it inline.

**Reward improves but much more slowly than the reference (still under 0.4 at iteration 200).** You recomputed `p = softmax(logits[ctx])` *after* mutating rows mid-sequence, or you're applying `LR * grad` per sequence instead of once per batch. The reference accumulates the whole batch's gradient into `grad`, then applies it once, divided by batch size.

**Samples become one repeated string very early (by iteration 50).** Your learning rate is applied per sequence (32× too big). Reward looks great; this is premature collapse, not success — the final-check batch will also be degenerate, and diversity is the thing module 14 grades you on.

# Reading the Lab Tab Like an Exam

1. Find the iteration where the mean-reward curve visibly inflects. Scrub the sample feed near it: which two-letter combinations appear first? (The reference run's answer starts with `th`.)
2. Compare the pinned iteration-1 samples' rewards with the reward of literally mashing home-row keys (`asdfjkl` scores ≈ 0.18 — compute why it isn't 0).
3. In the playground at temperature 0.3, generate five samples. How many are identical? Explain using the softmax-temperature formula, not vibes.

# What to Say in an Interview

> "Text generation is a policy: states are prefixes, tokens are actions, and a sequence-level score is a terminal reward. You can't backprop through sampling, so you use the score-function estimator — REINFORCE with a group-mean baseline, which is essentially what GRPO does at scale. The whole update is: whitened sequence advantage, broadcast to each token, times the softmax score onehot-minus-p at that token's context."

Every sentence of that is something you implemented this hour.

# Further Reading

- Karpathy's `makemore` (YouTube/GitHub) — the same bigram model trained the *supervised* way; watching both routes shape the same table is deeply clarifying.
- Shao et al. (2024), "DeepSeekMath," section 4 — GRPO's definition; map each symbol to a line of your `reinforce_step`.
