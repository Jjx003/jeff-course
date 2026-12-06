# What the numbers say

## Real labels

```text
 bits  train err  gzip bytes   penalty    bound
   32     0.0099         423    0.1533   0.1632
   16     0.0099         227    0.1123   0.1222
    8     0.0108          98    0.0739   0.0848
    4     0.0838          65    0.0603   0.1441
    2     0.2993          65    0.0603   0.3596
    1     0.4190          64    0.0598   0.4788
best bound: 0.0848 at 8 bits per weight
```

**With 95% confidence, this model's error rate on data it has never seen is at
most 8.5%.** Its training error is 1.1%. That guarantee was computed from the
training set, a quantizer, and `gzip` — no held-out data was used anywhere.

Twenty years ago producing a number like that for a real model was an open
problem. It is now a table you can generate in a second.

## The U-shape is the lesson

Read the two middle columns against each other.

Going from 32 to 8 bits, the training error barely moves (0.0099 → 0.0108)
while the file shrinks from 423 to 98 bytes. You described the same hypothesis
with a quarter of the bits, so the penalty falls from 0.153 to 0.074 and the
bound nearly halves.

Going from 8 to 1 bit, the file stops shrinking — it is already near the
floor of what gzip can represent — while the training error explodes from 1%
to 42%. You are no longer compressing the model; you are destroying it.

**Key idea:** the bound is a sum of two terms that move in opposite directions
under compression, so there is an optimum. Finding it is a genuine, practical
use of the theory: it tells you how far you can quantize before the model's
guarantee starts getting worse rather than better.

Notice also that the penalty stops improving below 4 bits (0.0603, 0.0603,
0.0598). Past that point every bit you remove is pure loss, because gzip has
already squeezed out the redundancy and all you are doing is damaging the
weights. If you were choosing a deployment precision on this model, 8 bits is
the answer and the bound said so without a validation set.

## Shuffled labels

```text
 bits  train err  gzip bytes   penalty    bound
   32     0.4811         423    0.1533   0.6343
   ...
    1     0.4874          65    0.0603   0.5477
best bound: 0.5477 at 1 bits per weight
```

Best achievable: **0.5477**. For a balanced two-class problem, guessing gets
0.5, so this bound is worse than useless — which is the right answer, since
the model learned nothing.

The gap is **0.4630**. The measure scores 0.08 on natural data and 0.55 on
randomized data, so it passes Zhang's test comfortably. Rademacher complexity
and VC dimension score identically on both, which is exactly why they fail it.

## Being precise about *why* it passes

Worth being honest, because it is easy to overclaim here.

In this lab the two arms are separated by the **empirical risk** term, not the
complexity term. Look at the 32-bit rows: both compress to 423 bytes, because
a least-squares solution on random labels is not much less compressible than
one on real labels when there are only 100 weights. What differs is that the
real-label model reaches 1% training error and the shuffled one is stuck at
48%.

The reason is that this model *cannot memorize*: with $d = 100$ and $n =
50{,}000$ there is no weight vector that fits 50,000 arbitrary labels. So the
shuffled arm fails at the fitting stage.

In the overparametrized regime — $d > n$, where the model *can* interpolate
random labels — the separation moves into the complexity term instead. The
interpolant for random labels is incompressible, because random labels contain
$n$ bits of genuinely irreducible information and any model reproducing them
must encode those bits somewhere. The interpolant for structured labels is
compressible. Same conclusion, different term carrying it.

Both routes are the bound working. It is the *sum* that distinguishes
learning from memorizing, and it is worth knowing which term is doing the work
in any given experiment.

## Scaling this up

The arithmetic for when non-vacuity is achievable is worth internalizing.

For the penalty to be below some target $t$, you need

$$C(h)\log 2 \lesssim 2nt^2 \quad\Longrightarrow\quad C(h) \lesssim \frac{2nt^2}{\log 2}\ \text{bits}$$

At $n = 50{,}000$ and $t = 0.07$: about 700 bits, or 88 bytes. Which is what
the table shows.

Now try a realistic model: 100M parameters, gzipping to 12MB, trained on
$n = 10^6$ examples. That is $6.7\times10^7$ nats against $2n = 2\times10^6$,
giving a penalty of 5.8 — vacuous by a wide margin. To fix it you would need
the compressed model under roughly 350KB.

**This is why non-vacuous bounds for large models are a research
contribution rather than an exercise.** The papers get there with much more
aggressive compression than gzip (low-rank and subspace reparametrizations,
learned quantization) and with **data-dependent priors** — using part of the
training data to build a prior already centred near the final model, so that
$\log\frac{1}{P(h)}$ measures only the distance travelled rather than the
whole description. That second trick is the bigger lever.

## What to take away

1. **"How well does it compress" is a computable proxy for "how well does it
   generalize."** Two checkpoints, same training loss: gzip both, prefer the
   smaller. One shell command, and it is the theory rather than a heuristic.

2. **Quantization has an optimum, and the bound finds it.** You already
   quantize for deployment. The same operation tightens a guarantee, and the
   sweep tells you where to stop.

3. **The bound distinguishes learning from memorizing.** That was supposed to
   be impossible. It is a table.
