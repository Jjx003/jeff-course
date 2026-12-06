# Compute a real generalization bound

Module 4 ended with a four-step recipe:

1. train a model, any way you like;
2. measure its training loss;
3. compress it and measure the filesize;
4. substitute into the bound.

This lab runs that recipe and gets a number: **with 95% confidence, this
model's error rate on data it has never seen is at most X.** Not an estimate
from a validation set — a guarantee, computed from the training set and a
gzip call.

Then it runs the same recipe on shuffled labels, and checks whether the bound
can tell the difference. That is the test Zhang et al. proposed and expected
nothing to pass:

> For any purported measure of generalization, we can now compare how it fares
> on the natural data versus the randomized data. If it turns out to be the
> same in both cases, it could not possibly be a good measure of
> generalization.

## The bound

From module 4, with a Solomonoff prior and $\Delta = 1$ for 0/1 loss:

$$R(h) \le \hat{R}(h) + \sqrt{\frac{C(h)\log 2 + \log\frac{1}{\delta}}{2n}}$$

where $C(h)$ is the number of **bits** needed to store $h$. Everything on the
right is measurable.

## The setup

- $n = 50{,}000$ examples, $d = 100$ features drawn from $\mathcal{N}(0,1)$.
- Labels $y = \operatorname{sign}(X w_{\text{true}})$ where $w_{\text{true}}$
  has its first 5 entries equal to 1 and the rest 0.

So the problem is linearly separable and only 5 of the 100 features matter.
The model does not know which 5.

## Part 1 — The pieces

**`train(X, y)`** — least squares onto the $\pm1$ targets,
`np.linalg.lstsq(X, y, rcond=None)[0]`, with predictions given by the sign.
Not the best classifier for this task, and that is fine; the bound applies to
whatever you hand it.

**`error_01(w, X, y)`** — the fraction of examples where
$\operatorname{sign}(Xw) \ne y$.

**`quantize(w, bits)`** — uniform quantization. Map $w$ linearly onto
$2^{\text{bits}} - 1$ levels between $-\max|w|$ and $+\max|w|$, then map back.
Return both the dequantized weights (to measure error with) and the raw bytes
that would have to be stored (to measure size with). The stored payload is the
integer codes plus the float32 scale — **the scale has to be counted**, exactly
as the per-group scales did in any quantization scheme.

**`complexity_bits(payload)`** — `8 * len(gzip.compress(payload, 9))`. A
gzipped file plus a decompressor is a program that outputs $h$, so its length
upper bounds $K(h)$.

**`bound(train_err, n_bits, n, delta)`** — the formula above, clipped at 1
since an error rate cannot exceed 1.

## Part 2 — Sweep the bit width on real labels

For each of 32, 16, 8, 4, 2 and 1 bits per weight: quantize, measure training
error with the *quantized* weights, measure the compressed size, and compute
the bound. Report the best.

**Measure the error with the quantized weights, not the originals.** The bound
applies to the hypothesis you are describing. If you describe a 4-bit model
you must report the 4-bit model's training error. Using the full-precision
error with the 4-bit filesize is not a valid bound — it is a bound on a model
you did not specify.

You should see a **U-shape**, and the reason is the whole point of the module.

## Part 3 — Do it again on shuffled labels

Permute the labels so they carry no information, retrain, and run the same
sweep.

## Part 4 — The verdict

Four booleans:

1. the real-label bound is below 0.5;
2. the shuffled-label bound is not;
3. the gap between them (print the number);
4. the best real-label bound uses fewer than 32 bits per weight.

## What you should see

The real-label bound should land somewhere near **0.08** — that is, a
guarantee that the model errs on at most about 8% of unseen data, against a
training error of about 1%. For a bound rather than a measurement that is a
respectable result, and it is computed from three lines of arithmetic.

The shuffled-label bound should be **above 0.5**, which for a two-class
problem means it is worse than a coin flip and tells you nothing. Correct: the
model learned nothing, and the bound knows.

**The gap is the result.** A measure that scored the same on both would be
useless by Zhang's test. This one separates them by roughly 0.46.

**Pitfall:** do not read the U-shape as "compression always helps". At 1 bit
the model is destroyed — training error goes to 42% — and the bound gets
worse even though the file is tiny. The bound is a sum of two terms that move
in opposite directions under quantization, and the optimum is where their
sum is smallest. Finding that point is a real, practical use of the bound.
