# A Language Model as a Policy

Time to cash in the reading's claim. You will train an actual language model with actual RL — everything real, only the scale is tiny.

The model: a **(27 × 26) table of logits**. Row 0 is the start-of-sequence context; row $1+i$ is "the previous letter was $i$." Each row softmaxes into a next-letter distribution. That's a language model with a one-character context window — a bigram model — and generating an 8-letter string from it is an 8-step episode in the token MDP.

The reward: a **pronounceability score**. The harness counts letter transitions in a 200-word English list and scores a generated string by how common its transitions are (0 to 1). Note what the reward is *not*: differentiable, per-token, or aware of your table. It just reads finished strings and emits a number — exactly the shape of a reward model's judgment.

## What to implement

1. `sample_sequence` — autoregressive generation: start at the BOS row, softmax, sample a letter, move to that letter's row, repeat 8 times. (You are implementing `model.generate()`. Enjoy how small it is.)
2. `reinforce_step` — REINFORCE over a batch of 32 generations: whiten batch rewards into advantages, then for every letter of every sequence apply the softmax score $(\mathbf{1}_a - p)$ to *that context's row*, scaled by the sequence's advantage. This is GRPO's group-relative update, one table row at a time.

Unit checks pin both exactly (a rigged table must force a deterministic sample; a two-sequence batch with rewards 1 and 0 must push the winner up and the loser down). Training checks require the final reward to at least double the untrained baseline and clear 0.45.

## Watch it in the Lab tab

The sample feed is the show. The first pinned samples are keyboard mash — `xqzjfwpd`, reward ≈ 0.1. Around iteration 60 the feed starts producing th-, -er, -re clusters; by 150 you get things like `stherthe` and `sthesthe` — not words, but unmistakably *English-shaped*, reward pushing 0.9. Watching gibberish acquire structure under nothing but a scalar reward is the single best intuition for what RLHF does to a real model.

- The **mean reward** curve is your training monitor: slow start (all strings equally bad → whitened advantages are pure noise), then a long acceleration as signal emerges.
- When training ends, the **playground** loads your trained table. Generate fresh samples at different temperatures: 0.3 is confident and repetitive, 1.0 is the training distribution, 2.0 melts back toward gibberish. You built the knob everyone argues about in API docs.

## Rules of engagement

Notice, before you start, that `reinforce_step` here and `policy_gradient` in module 10 are the same function wearing different clothes — write down the correspondence (what replaced `obs`? what replaced the outer product?). If you can fill that table from memory, the implementation is twenty minutes; if not, the exercise of filling it *is* the module.
