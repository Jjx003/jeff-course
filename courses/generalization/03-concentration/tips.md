# Using this tomorrow

## The snippet

```python
import math

def margin(n, delta=0.05, k=1, loss_range=1.0):
    """Hoeffding margin: the true risk is at most the measured one plus this,
    with probability 1 - delta, holding simultaneously for k hypotheses."""
    return loss_range * math.sqrt(math.log(k / delta) / (2 * n))
```

`margin(1000)` is `0.0387`. Keep it somewhere you will use it.

## Numbers worth memorizing

At 95% confidence with 0/1 loss, the one-sided margin is roughly
$1.22/\sqrt{n}$:

| $n$ | margin |
|---:|---:|
| 100 | 12 points |
| 1,000 | 3.9 points |
| 10,000 | 1.2 points |
| 100,000 | 0.4 points |

Two useful reflexes fall out. **Four times the data halves the bar.** And **a
1-point difference needs about 15,000 examples** to be distinguishable.

## Check yourself

> Your validation set has 500 examples. Model A scores 91.2%, model B scores
> 89.8%. Your colleague says A is better. Are they right?
>
> **Answer:** there is no evidence either way. The margin at $n = 500$ is
> $\sqrt{\log 20 / 1000} = 5.5$ points, and the observed gap is 1.4. The two
> intervals overlap heavily.
>
> Worth being careful about what this does and does not say. It does *not* say
> the models are equally good — absence of evidence is not evidence of
> absence. It says this experiment cannot tell. If you need to know, the
> options are a bigger validation set, a paired test (which is much more
> sensitive, because it compares the two models on the *same* examples and
> cancels the per-example difficulty), or accepting the uncertainty.
>
> The paired point is worth internalizing: comparing two models on identical
> data is a far better-powered experiment than comparing two independent
> measurements, and the bound above is the pessimistic unpaired version.

## Common mistakes

**Using the margin as a symmetric interval when you derived the one-sided
version.** $\sqrt{\log(1/\delta)/2n}$ bounds one direction. For a two-sided
interval use $\log(2/\delta)$. The difference is small but the reasoning
should be right.

**Forgetting $\Delta$ on an unbounded loss.** Hoeffding requires bounded
losses. Cross-entropy is unbounded above — a confidently wrong prediction has
arbitrarily large loss — so you cannot apply it directly. Either clip the loss
(and state that you did) or use a bound designed for unbounded losses. This is
a genuine technical obstacle in the LLM generalization bounds of module 5,
not a formality.

**Applying it to the training set.** This is the big one, and it is what
module 4 is about. Hoeffding assumes $h$ was fixed before seeing the data.
Your trained model was chosen *because* it does well on the training set, so
$\hat{R}(h^*)$ is a biased estimate of $R(h^*)$ and the inequality does not
apply. On a held-out set that you have not selected against, it does.

## Why $\sqrt{\log k}$ and not $k$

Worth pausing on, because it is what makes the next module possible.

The union bound adds probabilities: $k$ hypotheses cost $k\delta$ in failure
probability. But we do not pay in probability — we pay in the *margin*, and
the margin depends on $\log(1/\delta)$. So multiplying the budget by $k$ adds
$\log k$ inside a square root.

$$t = \sqrt{\frac{\log k + \log\frac{1}{\delta}}{2n}}$$

How much does that square root actually cost? Compare a million models
against one at the same $n$ and the same $\delta = 0.05$, so
$\log\frac{1}{\delta} = \log 20 = 3.0$. The $2n$ is common to both margins
and cancels in the ratio.

> **Derivation (a million models versus one):**
>
> $$\frac{t_{k=10^6}}{t_{k=1}} = \sqrt{\frac{\log 10^6 + \log 20}{\log 20}} = \sqrt{\frac{13.8 + 3.0}{3.0}} = \sqrt{5.6} = 2.4$$
>
> The $\log\frac{1}{\delta}$ term matters: dropping it and writing
> $\sqrt{13.8} = 3.7$ compares the million-model margin with a margin of zero,
> not with the one-model margin.

So comparing a million models costs 2.4 times the margin of comparing one —
not a million times. The table in the main article shows the same thing at
$k = 1{,}000$: $\pm 7.0$ points against $\pm 3.9$, a factor of 1.8.
**Searching a large space is cheap.** That single fact is why a generalization bound over an enormous
hypothesis space can be non-vacuous at all, and module 4 turns it from "cheap"
into "free, if you searched sensibly".

## Further reading

- Boucheron, Lugosi, Massart, *Concentration Inequalities* — the reference.
  Chapter 2 covers everything above.
- Shalev-Shwartz & Ben-David, *Understanding Machine Learning*, Appendix B.
  Shorter, and pitched at exactly this level.
- For practical intervals on accuracy, look up Clopper–Pearson (exact,
  conservative) and Wilson score intervals (tighter, nearly exact). Both are
  in `scipy.stats` and both beat Hoeffding for 0/1 loss.
