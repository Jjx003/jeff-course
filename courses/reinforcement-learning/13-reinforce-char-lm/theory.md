# Deeper: What This Miniature Preserves and What It Drops

## The correspondence table, filled in

| Module 10 (CartPole) | This lab | Real RLHF |
|---|---|---|
| obs = 4 floats | context row index | prompt + prefix through a transformer |
| logits = $W \cdot$ obs | logits = table row | LM head output |
| 2 actions | 26 letters | ~100k tokens |
| episode = until the pole falls | episode = 8 letters | episode = until EOS |
| reward = +1 per step | reward = score at the end | RM score at the end |
| whitened batch baseline | whitened batch baseline | GRPO group baseline / PPO critic |
| $(\mathbf{1}_a - p)\,\text{obs}^\top$ | $(\mathbf{1}_a - p)$ into one row | backprop through the transformer |

Only the last row changes character at scale: in a transformer the "table row" becomes a computed function, so the score gradient flows into shared weights and *generalizes across contexts*. The table can't generalize — row `q` learns nothing from row `t`'s experience. That is the honest cost of the miniature, and the only one.

![Three heatmaps of the full 27-by-26 bigram probability table, contexts as rows and next letters as columns. Left: the table built by counting a word list shows structured bright cells scattered through most rows. Middle: the table trained by REINFORCE from scratch on the pronounceability reward shows a sparser version of similar structure with a few very bright cells. Right: the table fine-tuned on the flawed letter-frequency proxy has nearly all its brightness concentrated in a single red-boxed column for the letter e.](/courses/reinforcement-learning/13-bigram-matrices.svg)

One privilege of a model this small: you can look at *all* of it at once. The middle panel is this module's lab seen from above — REINFORCE, fed nothing but a scalar reward, repainting a recognizable sketch of the same structure that supervised counting produced on the left. The right panel is module 14's cliff-hanger: the same optimizer pointed at a subtly wrong reward, one column devouring the whole model.

## Sparse terminal reward and per-token credit

The reward lands once, at sequence end, yet every letter's row gets updated. Where did per-token credit come from? From the estimator's structure: every action in the episode shares the episode's advantage. That's crude — the one bad letter in a good string gets reinforced along with the rest — but unbiased: over many samples, letters that *systematically* appear in bad strings accumulate negative pushes. Modern pipelines sharpen this with per-token value estimates or process reward models scoring intermediate steps; the crude shared-credit version is what your lab uses and what vanilla GRPO uses. It works better than it has any right to.

## Why learning starts slow, mechanically

At iteration 1 every string is uniformly random and rewards cluster near 0.15 with tiny spread. Whitening divides by that tiny std — advantages become large but *incoherently signed*: the "best" string in a batch of garbage is best by luck. Updates cancel. Signal emerges only when some transition (say `th`) becomes slightly overrepresented in above-average strings; its row tilts, `th` appears more, strings containing it win more reliably, the tilt compounds. The S-curve you see is that positive feedback igniting — the same data-flywheel as CartPole's breakout, now in a discrete space you can inspect: watch the sample feed at the moment the curve inflects and you can *name* the transitions that caught first.

## Temperature, now that you own one

Sampling with temperature $T$ replaces $p \propto e^{z}$ with $p \propto e^{z/T}$. The playground's slider is doing exactly that to your trained table. Three regimes worth internalizing while you have a model small enough to fully understand:

- $T \to 0$: argmax decoding. Your table's argmax chain from BOS is deterministic — follow it by hand and you'll predict the playground's $T=0.3$ output almost exactly.
- $T = 1$: the trained distribution, as REINFORCE shaped it.
- $T > 1$: flattens toward uniform — the pretrained-vs-random spectrum run backwards.

The training/decoding mismatch bites real systems (train at $T=1$, deploy greedy), and you can observe its miniature: your greedy chain is *more* repetitive than training samples ever were.

## Mode collapse, previewed

Run the lab past its 200 iterations (crank `ITERS` to 400) and the sample feed converges to one string repeated forever — reward ~1.0, diversity zero. Nothing is broken: the objective *is* maximized. The optimizer found the reward's argmax and parked the whole distribution on it. Real RLHF models exhibit the gentle version (distinctive phrasings, reduced variety), and it's one of the three diseases the KL leash treats. Module 14 gives the disease a proper demonstration and then the cure — the ITERS=400 experiment here is worth thirty seconds as foreshadowing.
