# A Language Model as a Policy

Time to cash in module 12's claim that a language model is a policy. You will train an actual language model with actual RL — everything real, only the scale is tiny.

The model: a **(27 × 26) table of logits**. Row 0 is the start-of-sequence context, BOS for short; row $1+i$ is "the previous letter was $i$." Each row softmaxes into a next-letter distribution. That's a language model with a one-character context window — a bigram model — and generating an 8-letter string from it is an 8-step episode in the token MDP.

The reward: a **pronounceability score**. The harness counts letter transitions in a list of about 200 common English words and scores a generated string by how common its transitions are (0 to 1). Note what the reward is *not*: differentiable, per-token, or aware of your table. It just reads finished strings and emits a number — exactly the shape of a reward model's judgment.

Put those two together and generating one string *is* an episode. The picture is worth holding onto, because it is the exact shape of RLHF with every size turned down:

![Top row: five boxes for the states of one generation, from the empty prefix BOS, through t and ti, to the finished eight-letter string tirerynd; each arrow is one sampled letter. Bottom row, right to left: score the string for pronounceability between 0 and 1; turn the score into an advantage against the batch, whitened; update the rows that were used, with all eight letters sharing one advantage.](/courses/reinforcement-learning/13-token-mdp.svg)

By the end you will have trained a language model with the same estimator that post-trains real ones, and you will have seen with your own eyes the one property that makes RL on text hard: a whole string earns a single number, and every letter in it has to share the credit.

## What to implement

1. `sample_sequence` — autoregressive generation: start at the BOS row, softmax, sample a letter, move to that letter's row, repeat 8 times. (You are implementing `model.generate()`. Enjoy how small it is.)
2. `reinforce_step` — REINFORCE over a batch of 32 generations: whiten batch rewards into advantages, then for every letter of every sequence apply the softmax score $(\mathbf{1}_a - p)$ to *that context's row*, scaled by the sequence's advantage. Accumulate the whole batch's gradient first, then apply it once. This is the advantage computation at the heart of GRPO, one table row at a time.

Unit checks pin both exactly. A rigged table must force a deterministic sample. A two-sequence batch with rewards 1 and 0 must push the winner's first letter up and the loser's down, and — because both sequences start from the same BOS row with opposite advantages — must leave every *other* letter's BOS logit at exactly zero, which only happens if the gradient is computed from the unchanged table before any of it is applied. Training checks require the final reward to at least double the untrained baseline and clear 0.45.

## Watch it in the Lab tab

The sample feed is the show. Every tenth iteration it pins two strings: the batch's first sample and its best. At iteration 1 they are keyboard mash — `wwvgcypa` (reward 0.19) and the luckiest of 32 random strings, `winsowas` (0.52) — while the batch averages 0.16. In the reference run the pinned strings start with `s` around iteration 50, with `st` from about 80, and with `sth` from 120 (`sthfreme`, 0.66); by 180 you get `stherthe` (0.91) — not a word, but unmistakably *English-shaped*. Watching gibberish acquire structure under nothing but a scalar reward is the single best intuition for what RLHF does to a real model.

- The **mean reward** curve is your training monitor: flat near 0.15 for about 40 iterations, a slow drift to about 0.22 by iteration 80, then a steady climb to about 0.69 at iteration 200 as the first transitions catch and compound.
- When training ends, the **playground** loads your trained table. Generate fresh samples at different temperatures: 0.3 is confident and repetitive, 1.0 is the training distribution, 2.0 melts back toward gibberish. You built the knob everyone argues about in API docs.

## Rules of engagement

Notice, before you start, that `reinforce_step` here and `policy_gradient` in module 10 are the same function wearing different clothes — write down the correspondence (what replaced `obs`? what replaced the outer product?). If you can fill that table from memory, the implementation is twenty minutes; if not, the exercise of filling it *is* the module.
