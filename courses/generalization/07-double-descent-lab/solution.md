# What the numbers say

```text
    d   train MSE    test MSE     ||w||    N_eff
    1      0.4847      0.5053    0.4707     1.00
   25      0.0288      0.0525    0.2244    25.00
   50      0.0093      0.0386    0.1932    50.00
   75      0.0033      0.0533    0.2291    75.00
   90      0.0010      0.0971    0.3054    89.99
  100      0.0000     11.6376    2.3768    99.52
  110      0.0000      0.1023    0.3076    99.99
  125      0.0000      0.0417    0.1992   100.00
  200      0.0000      0.0100    0.0988   100.00
  500      0.0000      0.0026    0.0496   100.00
```

## The three regimes

**Classical descent, $d = 1$ to $50$.** Test error falls from 0.505 to 0.039.
Each new feature is another noisy look at $y$, and averaging them cancels
noise. Nothing surprising.

**Classical overfitting, $d = 50$ to $100$.** Test error rises to 11.64. This
is the textbook U, and the textbook explanation is right: you are estimating
more parameters than the data can support, and the estimates get noisy.

**The second descent, $d = 100$ to $500$.** Test error falls to **0.0026** —
fifteen times better than anything the classical regime managed, using five
times more parameters than data points.

## The fact that rules out the obvious explanation

```text
training error is zero throughout the second descent: True
```

Every model from $d = 110$ to $d = 500$ fits the training data exactly. Not
approximately — the training MSE is zero to machine precision.

So whatever improves between them, **it is not a better fit**, and it is not
extra flexibility either, because every one of these models has already
achieved the most a model can achieve on the training set. The usual language
of the bias-variance trade-off has nothing left to say here: bias is zero
throughout and "capacity" is saturated.

Something else is varying. Part 3 shows what.

## What saturates and what does not

```text
d= 100  parameters  100  N_eff   99.52  ||w|| 2.3768
d= 125  parameters  125  N_eff  100.00  ||w|| 0.1992
d= 200  parameters  200  N_eff  100.00  ||w|| 0.0988
d= 500  parameters  500  N_eff  100.00  ||w|| 0.0496
```

The parameter count goes 100, 125, 200, 500 — a factor of five.

The **effective dimension** goes 99.5, 100, 100, 100. It stops.

It has to. $X^\top X$ is $d \times d$ but has rank at most $n = 100$, so at
most 100 nonzero eigenvalues, so $N_{\text{eff}} \le 100$ however large $d$
gets. **The data has 100 directions of information to give and no more.**

Meanwhile $\|w\|$ collapses: 2.38 at the threshold, 0.05 at $d = 500$ — a
factor of 48.

**Key idea:** past the interpolation threshold, adding parameters does not add
effective dimensions. What it adds is *room*. With more directions available,
there are more ways to interpolate the data, and the minimum-norm rule picks
the smallest of a larger set — which gets smaller as the set grows. The model
is becoming simpler by every measure that matters while its parameter count
climbs.

## Why the spike is at exactly $d = n$

At $d = 100$ the system is exactly determined: one solution, no freedom. The
model is *forced* to use all 100 directions of $X^\top X$, including the ones
with tiny eigenvalues that carry almost no information about $y$. Inverting a
near-zero eigenvalue produces an enormous coefficient, which is why $\|w\|$
peaks at 2.38 there.

At $d = 99$ there is no interpolating solution and least squares compromises.
At $d = 101$ there are infinitely many and the minimum-norm rule can *avoid*
the bad directions. Only at exactly $d = n$ is the model pinned to the worst
available answer.

This is also why the peak is so variable across seeds — it depends on how
small the smallest eigenvalue happens to be, which is a random quantity with a
heavy tail. Averaging over 20 seeds is what makes the peak reproducible.

Random matrix theory makes this precise: the Marchenko–Pastur distribution
describes the eigenvalue density of $X^\top X$ and predicts that the smallest
eigenvalue approaches zero exactly as $d/n \to 1$, then moves away from zero
again as $d/n$ grows. The spike, its position and its decay are all in that
one result.

## Tying it back

Every previous module now has something to say about this table.

**Module 4's bound.** In the second descent $\hat{R}$ is fixed at zero, so the
bound is driven entirely by the complexity term. Weights with smaller norm
quantize and compress into fewer bits, so the term falls and the bound falls
with it.

**Module 6's volume argument.** More dimensions means flat, low-norm
solutions occupy more of the space, so the tie-breaking rule finds better ones.

**module 2's free parameters.** The extra directions are unconstrained by the
data — the data neither narrowed them nor moved them — so they contribute
nothing to any sensible complexity penalty. That claim, made concrete.

Four routes, one conclusion: **the parameters you add past the interpolation
threshold are free, and they make the solution you land on simpler.**

## What to take away

1. **Do not stop at the interpolation threshold.** It is the single worst
   place to be. If you are sweeping model size and error is rising, the
   instinct to back off is wrong — going further often lands you well below
   where you started.

2. **Training error tells you nothing in the interpolating regime.** Every
   model has zero. Selection among them has to use something else, and
   "something else" is norm, compressibility, or effective dimension.

3. **Parameter count and complexity are different quantities, and here they
   move in opposite directions.** $d$ multiplies by five while $N_{\text{eff}}$
   is flat and $\|w\|$ drops by 48×. Any story that treats parameters as
   complexity predicts the wrong sign.
