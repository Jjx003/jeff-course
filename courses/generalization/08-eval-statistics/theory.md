# Why these four corrections and not others

Four things can make an eval number mean less than it appears: the wrong
variance, a noisy label, a selection effect, and a contaminated test set. They
are not an arbitrary list. Each one breaks a different assumption in the
Hoeffding argument from module 3, and it is worth seeing which.

Module 3's bound needs three things: the loss is **bounded**, the samples are
**independent**, and the hypothesis is **fixed before you look at the data**.

- Pairing is not a violation at all — it is a free improvement available
  because Hoeffding uses the range when the variance is smaller.
- A noisy judge means you are measuring a *different quantity* than the one
  you named.
- Selection violates "fixed before you look" — it is module 3's union-bound
  trap wearing different clothes.
- Contamination violates independence between the test sample and the
  hypothesis, which is the assumption everything rests on.

## Pairing: the variance was always there

Hoeffding's inequality is distribution-free, and it pays for that generality
by using $\Delta$, the range. For 0/1 loss, $\Delta = 1$, and the bound
behaves as though the loss could be anywhere in $[0,1]$ with equal ease.

For a paired difference this is badly pessimistic, and it is worth being
precise about *why*, because the obvious guess is wrong.

The variable $d_i = a_i - b_i$ has range 2 — it lives in $\{-1, 0, +1\}$ —
which is twice the range of $a$ or $b$ alone. So you might expect pairing to
hurt under Hoeffding. It does not, quite, but it barely helps. Here are all
four intervals on the running comparison at $n = 800$, two-sided at 95%:

| method | margin |
|---|---:|
| Hoeffding on $a$ and $b$ separately, union-bounded | $\pm 10.47$ pts |
| Hoeffding directly on $d$ | $\pm 9.60$ pts |
| CLT, unpaired | $\pm 3.21$ pts |
| CLT, paired at 5% disagreement | $\pm 1.55$ pts |

**Claim:** the gain from pairing comes from using the *variance* of $d$, not
from pairing as such. Under Hoeffding, pairing buys 8%. Under a
variance-aware interval, it buys a factor of 2.

The reason is visible in the numbers Hoeffding actually uses. Its effective
variance proxy for a variable of range $\Delta$ is $\Delta^2/4$, which for
$d$ is $1$. The real variance of $d$ at a 5% disagreement rate is
$\rho_{\text{dis}} - \delta^2 = 0.0498$. Hoeffding is working with a variance
twenty times too large, which is a factor of $\sqrt{20} = 4.5$ in width, and
it has no way to know better — that is the price of being distribution-free.

A variance-aware interval does know better. In practice this means the
central limit theorem, which is what a "$\pm 1.96 \times \text{SE}$" interval
is, and which is what Miller (2024) recommends.

That trade is not free — the CLT interval is asymptotic where Hoeffding is
exact at every $n$ — but at $n$ in the hundreds with a mean far from 0 or 1,
the approximation is very good, and the factor of 2 in width is worth far more
than the exactness.

**Aside:** if you want a variance-aware interval that is still a genuine
finite-sample bound, empirical Bernstein is the tool, and module 3 mentioned
it in passing for exactly this reason. It sits between the two: tighter than
Hoeffding, wider than the CLT, valid at every $n$.

## Pairing has a name, and it is old

Testing two binary classifiers on the same items is **McNemar's test** (1947).
Its classical form throws away even more than the paired standard error does:
it observes that the questions both models got right, and the questions both
got wrong, carry *no information at all* about which is better, and conditions
on the discordant pairs alone.

If $n_{10}$ is the count where A is right and B is wrong, and $n_{01}$ the
reverse, McNemar's test asks whether $n_{10}$ out of $n_{10}+n_{01}$ is
surprising under a fair coin. In the running example at a 5% disagreement
rate that is 25 out of 40 — a question you can answer with a binomial table
and no normal approximation anywhere.

This is the same idea as the paired standard error, and it is a good sanity
check when $n_{10}+n_{01}$ is small enough that the CLT is doing real work.

## Judge noise: attenuation, and why it is not symmetric with bias

The attenuation result is worth stating precisely because it has an exact
form and an exact remedy.

> **Derivation (attenuation under independent judge error):** let the true
> verdict be $T \in \{0,1\}$ with $\Pr[T=1] = p$, and let the judge report
> $J = T$ with probability $1-\varepsilon$ and $J = 1-T$ with probability
> $\varepsilon$, independently of $T$. Then
>
> $$\Pr[J=1] = \Pr[T=1](1-\varepsilon) + \Pr[T=0]\varepsilon = p(1-\varepsilon) + (1-p)\varepsilon$$
>
> Expanding and collecting the $p$ terms:
>
> $$= p - p\varepsilon + \varepsilon - p\varepsilon = p(1 - 2\varepsilon) + \varepsilon$$
>
> Subtracting $\tfrac12$ from both sides makes the shrinkage visible:
>
> $$\Pr[J=1] - \tfrac12 = \left(p - \tfrac12\right)(1-2\varepsilon)$$

So the signal is multiplied by $(1-2\varepsilon)$ while the noise is not, and
the number of items needed for a given power scales as
$1/(1-2\varepsilon)^2$. At $\varepsilon = 0.5$ the judge is a coin and no
amount of data helps, which the formula reports as infinity — a good sign it
is the right formula.

**The remedy is that you can invert it.** If you know $\varepsilon$ — from a
human-labelled calibration set — you can recover $p$ from $p_{\text{obs}}$
exactly. This is why spending a few hundred human labels on measuring your
judge is usually a better investment than spending them on the eval itself.

**Pitfall:** none of this survives if the judge's errors correlate with which
model produced the answer. A judge that prefers longer outputs does not
attenuate your effect, it *manufactures* one, and it does not shrink with $n$.
Zheng et al. (2023) named three such failure modes — position bias, verbosity
bias, and self-enhancement bias, the last being a model's tendency to favour
its own outputs. Position bias has a cheap fix: present each pair in both
orders and average. Verbosity bias needs an explicit correction, which is what
length-controlled AlpacaEval does.

## Selection: module 3's union bound, restated

Module 3 showed that comparing $k$ models costs a factor $\sqrt{\log k}$ in
the margin. The selection trap is the same fact viewed from the other side:
instead of widening the interval by $\sqrt{\log k}$, you keep the interval and
the *point estimate* moves up by roughly that much.

For $k$ independent estimates with standard error $\sigma$, the expected
maximum exceeds the truth by about $\sigma\sqrt{2\log k}$. This is an
asymptotic result and it overshoots at small $k$ — you will measure +2.10
points at $k=20$ where the rule predicts +2.81 — but the shape is right: the
penalty grows, and it grows slowly, like the square root of a logarithm.

The practical consequence is a rule you can state in one line: **the variant
you selected needs a fresh eval set before you report its number.** Selection
and estimation cannot use the same data. This is exactly the train/test
distinction from the start of the course, applied one level up, to your own
prompt engineering.

## Contamination: why the permutation test is exact

The contamination test deserves its own note because it is the only tool here
that gives a *guaranteed* false-positive rate with no distributional
assumption whatsoever.

**Theorem (validity of the permutation p-value):** let $S$ be any function
that scores an ordering of the benchmark. Under the null hypothesis that the
benchmark's ordering is exchangeable with respect to the model — which is
exactly what "the model never saw this benchmark in this order" means — the
p-value

$$\hat{p} = \frac{1 + \#\{\text{sampled permutations } \pi : S(\pi) \ge S(\text{canonical})\}}{1 + \#\{\text{sampled permutations}\}}$$

satisfies $\Pr[\hat{p} \le \alpha] \le \alpha$ for every $\alpha$.

> **Derivation:** under the null, the canonical ordering is exchangeable with
> the sampled permutations, so all $m+1$ orderings in hand (the canonical one
> plus $m$ samples) are equally likely to hold any rank by score. The
> canonical ordering's rank is therefore uniform on $\{1, \dots, m+1\}$, and
> $\hat{p}$ is that rank divided by $m+1$. A uniform draw on
> $\{\frac{1}{m+1}, \dots, 1\}$ lands at or below $\alpha$ with probability
> at most $\alpha$. Ties are handled by the $\ge$, which can only make
> $\hat{p}$ larger, so the bound survives them.

Two things follow that are easy to miss.

The $+1$ in the numerator and denominator is **not** a smoothing hack. Drop it
and a clean model whose canonical ordering happens to beat all $m$ samples
reports $\hat{p} = 0$, which is a false claim of certainty. The $+1$ counts
the canonical ordering as one of the draws, which is what it is.

And the guarantee holds **for any scoring function $S$**. You can pick a bad
one and get a useless test, but you cannot pick one that makes the test lie.
That is a rare property and it is why this approach is worth knowing.

Oren et al. (2023) additionally shard the benchmark and combine per-shard
tests, which buys much more power for small p-values than a single test on the
whole thing. Their published results detect contamination in models as small
as 1.4B parameters on test sets of 1000 examples.

**Pitfall:** the test detects *memorized ordering*, not memorized content. A
model trained on a shuffled copy of the benchmark, or on the questions
individually scraped from different pages, is genuinely contaminated and this
test will not see it. A clean p-value is weak evidence, not a clearance.

## What this buys you in practice

**Pair everything, and record per-question results.** The cost is storing an
array instead of a mean, and the payoff is somewhere between 1x and 10x your
annotation budget depending on how similar your models are. There is no case
in which pairing is worse, and you cannot add it after the fact.

**Report the disagreement rate alongside the accuracies.** It is the number
that determines whether your comparison can resolve anything, and almost
nobody reports it.

**Run a power calculation before the eval, not after.** If a 1-point
difference matters to your decision and you have 800 questions, you now know
in advance that an unpaired analysis cannot deliver it — and that a paired one
can if the models are close enough. That is a five-minute calculation that can
save a week.

**Spend labels on calibrating the judge.** Knowing $\varepsilon$ lets you
invert the attenuation and tells you how much of your budget the judge is
consuming. Not knowing it means your effect sizes are wrong by an unknown
factor.

**Hold out a selection set.** If you tuned prompts against an eval, that eval
no longer measures your system. Keep a second one sealed.

**Treat a benchmark's age as a contamination prior.** Anything published
before the model's training cutoff should be assumed compromised until shown
otherwise, and the burden of proof runs that way round.
