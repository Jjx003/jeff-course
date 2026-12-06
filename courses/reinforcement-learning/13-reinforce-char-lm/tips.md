# Debugging Guide

**`sampling follows the logits: False`.** Your context chain is off by one. After sampling letter index `a`, the next context row is `a + 1` — row 0 belongs to BOS alone. Using row `a` shifts every conditional by one letter and the rigged-table check catches it immediately.

**`above-baseline sequences push their logits up: False`.** Either the sign is flipped (`p - onehot`), or you indexed the update into the *sampled letter's* row instead of the *context* row. The gradient explains what to do in a situation; the situation is the row you were in when you chose.

**Mean reward flatlines around 0.15 forever.** Advantages aren't whitened. Early rewards have a standard deviation of about 0.12, so raw `r - baseline` advantages are around ±0.1, roughly ten times smaller than whitened ones, and the effective learning rate is too small to start the flywheel: the final mean is 0.150, against 0.680 for the reference. Divide by the std.

**`the batch gradient is computed first, then applied once: False`.** You changed the table before the whole batch's gradient was computed — applying an update per sequence, or writing into `logits[ctx]` inside the letter loop. How bad it looks depends on the scale:

- **`LR * grad` applied per sequence, without dividing by the batch size** (32× too big). Samples collapse onto one string by about iteration 25 (`wallllll`, reward 0.905, every sample identical). Both training checks would pass on that collapsed policy, which is exactly why this unit check exists: this is premature mode collapse, not success.
- **The update divided by the batch size but applied per sequence, or mid-sequence.** The training curve is indistinguishable from the reference (final 0.671 or 0.682 against 0.680). Only the unit check sees it. It is still wrong: later sequences in the batch are scored with probabilities from a table the earlier ones already moved, so this is no longer the REINFORCE estimator.

Fix: accumulate the whole batch into `grad`, then apply `logits += LR * grad / len(batch)` once.

**Not a bug here: overflow.** The provided `softmax` subtracts the row max, and you should use it rather than re-rolling one inline. But in this lab a raw `np.exp` would not overflow either: the trained table's largest gap within a row is about 8.4, and float64 `exp` overflows only past about 709. If you see NaN, look for a `log(0)` or a division by a zero std instead.

# Reading the Lab Tab Like an Exam

1. Find the iteration where the mean-reward curve starts climbing. Scrub the sample feed near it: which two-letter combinations appear first? (In the reference run, the pinned strings start with `st` from about iteration 80, and `th` follows.)
2. Compare the pinned iteration-1 samples' rewards with the reward of literally mashing home-row keys (`asdfjkl` scores 0.10 — compute why it isn't 0).
3. In the playground at temperature 0.3, generate five samples. How many are identical? Explain using the softmax-temperature formula, not vibes.

# What to Say in an Interview

> "Text generation is a policy: states are prefixes, tokens are actions, and a sequence-level score is a terminal reward. You can't backprop through sampling, so you use the score-function estimator — REINFORCE with a whitened group-mean baseline, which is GRPO's advantage; GRPO then wraps it in PPO's clipped ratio and a KL penalty. The whole update is: whitened sequence advantage, broadcast to each token, times the softmax score onehot-minus-p at that token's context."

Every sentence of that is something you implemented this hour.

# Further Reading

- Karpathy's `makemore` (YouTube/GitHub) — the same bigram model trained the *supervised* way; watching both routes shape the same table is deeply clarifying.
- Shao et al. (2024), "DeepSeekMath," section 4 — GRPO's definition; map the advantage's symbols to lines of your `reinforce_step`, and note which terms (the clipped ratio, the KL) your lab leaves out.
