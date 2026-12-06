# Concentration: how close is an average to the truth?

Start with a question you have a practical stake in.

You evaluate a model on 1,000 held-out examples and get 87% accuracy. What is
its accuracy on the whole distribution? Not "approximately 87%" — give me an
interval, and tell me how confident you are.

Most people cannot answer this, and it is a two-line calculation. By the end
of this module you will do it in your head, and you will also have the exact
tool the generalization bound in module 4 is built from. They are the same
tool.

## What we want and what we have

Two quantities, and the whole subject is the gap between them.

**Definition (empirical risk):** the average loss on the data you have.

$$\hat{R}(h) = \frac{1}{n}\sum_{i=1}^{n} R(h, x_i)$$

**Definition (expected risk):** the average loss over the whole distribution —
what you actually care about, and cannot measure.

$$R(h) = \mathbb{E}[R(h, x)]$$

$\hat{R}$ is an estimate of $R$ from a finite sample. The law of large numbers
says $\hat{R} \to R$ as $n \to \infty$, which is reassuring and useless: your
$n$ is 1,000, not infinity, and the law says nothing about how far off you
might be at 1,000.

Hoeffding's inequality answers exactly that.

## Hoeffding's inequality

**Theorem (Hoeffding):** let $R(h, x_1), \dots, R(h, x_n)$ be independent
random variables, each confined to an interval of width $\Delta$. Then for any
$t > 0$,

$$\Pr\left[R(h) \ge \hat{R}(h) + t\right] \le \exp\left(-\frac{2nt^2}{\Delta^2}\right)$$

Read the pieces:

- **$t$** is how badly you are asking to be fooled — how far the truth might
  exceed your measurement.
- **$n$** is the sample size. It sits in the exponent, so the probability of
  being fooled decays *exponentially* in the amount of data.
- **$t^2$**, also in the exponent. Being fooled by twice as much is
  exponentially harder in the square.
- **$\Delta$** is the range of the loss. For 0/1 accuracy, $\Delta = 1$. A
  loss with a wider range concentrates more slowly, which is intuitive: one
  observation can move the average further.

**Key idea:** the two ingredients are *independence* and *boundedness*. That is
all. Nothing is assumed about the distribution of the data — not Gaussianity,
not symmetry, nothing. This is why the inequality shows up everywhere.

## Turning it into an error bar

The form above answers "what is the chance I am wrong by $t$?". In practice
you want the reverse: "I will accept a 5% chance of being wrong — how far
off could I be?"

Set the right-hand side equal to $\delta$ and solve for $t$. This inversion is
worth doing once by hand because you will see it in every bound from here on.

> **Derivation (inverting Hoeffding):** we want the failure probability to
> equal $\delta$:
>
> $$\exp\left(-\frac{2nt^2}{\Delta^2}\right) = \delta$$
>
> Take the logarithm of both sides:
>
> $$-\frac{2nt^2}{\Delta^2} = \log \delta$$
>
> Both sides are negative, since $\delta < 1$. Multiply by $-1$ and use
> $-\log\delta = \log\frac{1}{\delta}$:
>
> $$\frac{2nt^2}{\Delta^2} = \log\frac{1}{\delta}$$
>
> Solve for $t$:
>
> $$t = \Delta\sqrt{\frac{\log \frac{1}{\delta}}{2n}}$$

So, with probability at least $1 - \delta$,

$$\boxed{\;R(h) \;\le\; \hat{R}(h) \;+\; \Delta\sqrt{\frac{\log\frac{1}{\delta}}{2n}}\;}$$

**Look at the shape of that expression, because module 4's bound has exactly
the same shape.** A measured quantity, plus a term that shrinks like
$1/\sqrt{n}$ and grows like $\sqrt{\log(1/\text{confidence})}$. The only thing
module 4 adds is one more term inside the square root.

## Your validation set, with an error bar

Now answer the opening question. $n = 1000$, $\Delta = 1$ (accuracy is in
$[0,1]$), $\delta = 0.05$:

$$t = \sqrt{\frac{\log 20}{2000}} = \sqrt{\frac{2.996}{2000}} = 0.0387$$

**Your 87% accuracy means the true accuracy is at least 83.1%, with 95%
confidence.** Not 87%. The measurement has a $\pm 3.9$ point margin, and if
you have ever seen two models reported as 87.2% and 87.6% on a 1,000-example
validation set and believed the ordering, this is the number that should have
stopped you.

Scaling with $n$:

| $n$ | margin at 95% |
|---:|---:|
| 100 | $\pm 12.2$ points |
| 1,000 | $\pm 3.9$ points |
| 10,000 | $\pm 1.2$ points |
| 100,000 | $\pm 0.4$ points |

![The 95% Hoeffding margin against sample size on log-log axes, with separate lines for comparing one, ten and a hundred models](/courses/generalization/hoeffding-margin.svg)

The extra lines are the subject of the next section, and they are worth
noticing now: they are almost on top of each other. Measuring is expensive and
comparing is nearly free.

**Pitfall:** the $\sqrt{n}$ is the thing to internalize. To *halve* your error
bar you need **four times** the data. This is why validation sets are the size
they are, and why chasing a 0.2-point improvement on a small benchmark is
usually measuring noise.

## The union bound

One more tool, and it is almost too simple to state.

**Theorem (union bound):** for any events $A_1, A_2, \dots$,

$$\Pr\left[\bigcup_i A_i\right] \le \sum_i \Pr[A_i]$$

The probability that *at least one* of several things happens is at most the
sum of their individual probabilities. It is true because summing
double-counts the overlaps, so the sum is an overestimate. No independence is
required, which is what makes it so widely usable.

Trivial, and it is the load-bearing step of module 4.

## Why you need it: the trap in comparing models

Here is the practical consequence, and it is the bridge to the next module.

Hoeffding's bound holds for **one** hypothesis, fixed before you look at the
data. Evaluate 100 model variants on the same validation set and pick the best
one, and the guarantee is gone. Each model had a 5% chance of looking better
than it is; with 100 of them, the chance that *at least one* got lucky is much
larger — and you specifically selected the luckiest.

The union bound repairs it. If you want all 100 estimates to hold
simultaneously with probability $1 - \delta$, give each a failure budget of
$\delta/100$, so that the total is at most $\delta$. The margin becomes

$$t = \sqrt{\frac{\log\frac{100}{\delta}}{2n}}$$

| models compared | margin at $n=1000$, 95% |
|---:|---:|
| 1 | $\pm 3.9$ points |
| 10 | $\pm 5.2$ points |
| 100 | $\pm 6.2$ points |
| 1,000 | $\pm 7.0$ points |

**Key idea:** the cost of searching is only $\sqrt{\log k}$ in the number of
things you tried. Comparing a thousand models instead of one widens your error
bar by less than a factor of two. That logarithm is the most important
feature of this whole subject, and module 4 is built entirely on making it
work for you.

## What this buys you in practice

**Put an error bar on every held-out number you report.** Two lines:

```python
import math
margin = math.sqrt(math.log(1 / 0.05) / (2 * n))
```

If the gap between two models is smaller than that margin, you do not have
evidence of a difference. This is the single most useful thing in the module,
and almost nobody does it.

**Budget your validation set deliberately.** If you need to distinguish 1
accuracy point, you need $t \le 0.01$, so $n \ge \log(20)/(2 \times 0.0001)
\approx 15{,}000$ examples. Decide that before running experiments rather
than discovering it afterwards.

**Treat your validation set as a consumable.** Every model you compare on it
spends a little of its reliability, and the union bound quantifies how much.
The logarithm means this is forgiving — hundreds of comparisons are fine — but
it is not free, and it is why a test set you touch once is worth keeping
separate.

**Tighter tools exist and the shape stays the same.** Hoeffding ignores
variance, so it is conservative when the loss is concentrated. Bernstein's
and empirical-Bernstein inequalities use the variance and are tighter for
low-error models; the binomial tail gives exact intervals for 0/1 loss. All of
them produce the same "measurement plus a $1/\sqrt{n}$-ish term" shape, so the
reasoning transfers unchanged.

## Where this is going

You now have a guarantee for one fixed hypothesis, and a way to extend it to
finitely many. The problem module 4 solves is that the hypothesis you actually
care about — the one your optimizer returned — was chosen *after* looking at
the data, out of a space that may be astronomically large.

Handling that with a plain union bound would cost $\log|\mathcal{H}|$, which
for any real model class is hopeless. The fix is to spend the failure budget
*unevenly*, and it turns out that the right way to spread it is exactly a
prior.
