# Where Hoeffding comes from, and what beats it

## The proof sketch

You do not need this to use the inequality, but the technique — the
**Chernoff method** — is the standard way every concentration bound is
proved, so seeing it once makes the whole family legible.

Let $S = \sum_i (R(h,x_i) - \mathbb{E}[R(h,x_i)])$, the total deviation. We
want $\Pr[S \ge nt]$ to be small.

**Step 1: exponentiate.** For any $s > 0$, the event $S \ge nt$ is the same
event as $e^{sS} \ge e^{snt}$, because $e^{sx}$ is increasing. Now apply
Markov's inequality — for a non-negative random variable $Z$, $\Pr[Z \ge a]
\le \mathbb{E}[Z]/a$:

$$\Pr[S \ge nt] = \Pr\left[e^{sS} \ge e^{snt}\right] \le \frac{\mathbb{E}[e^{sS}]}{e^{snt}}$$

**Step 2: factor.** The $x_i$ are independent, so $\mathbb{E}[e^{sS}] =
\prod_i \mathbb{E}[e^{s(R_i - \mathbb{E}R_i)}]$. A product of $n$ identical
terms. **This is the only place independence is used**, and it is why the
inequality fails for correlated data.

**Step 3: bound each factor.** Hoeffding's lemma says that for a variable in
an interval of width $\Delta$ with mean zero, $\mathbb{E}[e^{sX}] \le
e^{s^2\Delta^2/8}$. This is where boundedness enters.

**Step 4: optimize.** Combining, $\Pr[S \ge nt] \le \exp(ns^2\Delta^2/8 -
snt)$. We are free to pick any $s > 0$, so pick the one that makes this
smallest: $s = 4t/\Delta^2$. Substituting gives $\exp(-2nt^2/\Delta^2)$, which
is the theorem.

**Key idea:** every bound of this family follows the same four steps and
differs only in step 3. Bernstein's inequality uses a sharper lemma that
involves the variance; sub-Gaussian bounds assume the tail behaviour directly.
If you can recognize the pattern, a new concentration inequality is just a new
step 3.

## When Hoeffding is too loose

Hoeffding only knows the *range* of your loss, not its *spread*. That makes it
conservative whenever the loss is concentrated well inside its range.

The extreme case is a very accurate model. Suppose your true error rate is
1%. The 0/1 loss is in $[0,1]$, so $\Delta = 1$ and Hoeffding gives a $\pm
3.9$ point margin at $n = 1000$. But a variable that is 0 ninety-nine times in
a hundred has variance $0.01 \times 0.99 \approx 0.01$, standard deviation
$0.1$ — far smaller than the range suggests.

**Bernstein's inequality** uses the variance and gives roughly

$$t \approx \sqrt{\frac{2\sigma^2 \log\frac{1}{\delta}}{n}} + \frac{\Delta\log\frac{1}{\delta}}{3n}$$

With $\sigma^2 = 0.01$ this is about $\pm 0.9$ points rather than $\pm 3.9$ —
four times tighter, because it exploits the fact that a low-error model's loss
barely varies. The **empirical Bernstein** variant estimates $\sigma^2$ from
the sample, so you do not need to know it in advance.

**Pitfall:** the practical consequence is that Hoeffding-based error bars are
most misleading exactly where you care most — for strong models with low
error. If your measured accuracy is 99% and Hoeffding says $\pm 3.9$ points,
that interval extends above 100%, which should tell you the tool is the wrong
one. For 0/1 loss specifically, use an exact binomial interval
(Clopper–Pearson) instead; `scipy.stats.binomtest(...).proportion_ci()` gives
it directly.

## What breaks the independence assumption

Step 2 needs the losses to be independent. Three common ways that fails,
worth recognizing:

**Sequence data.** Tokens in a document are not independent, so a
per-token loss averaged over one document has far less effective sample size
than the token count suggests. Bounds for language models handle this
explicitly — it is one of the technical contributions of the LLM bounds you
will meet in module 5.

**Repeated evaluation on the same examples.** Comparing checkpoints on a fixed
validation set gives correlated estimates. The union bound still applies (it
needs no independence), but the *correlation* means the comparisons are less
informative than they look.

**Grouped data.** Multiple samples from the same patient, user or document.
The effective $n$ is closer to the number of groups than the number of rows,
and treating rows as independent will overstate your confidence, sometimes by
an order of magnitude.

## The two-sided version

Everything above bounds one direction: how much the truth could *exceed* your
measurement. That is the direction that matters for generalization — you want
to know the test error is not much worse than the training error.

For a symmetric interval, apply the bound in both directions and give each
half the budget, so each uses $\delta/2$:

$$\Pr\left[\left|R(h) - \hat{R}(h)\right| \ge t\right] \le 2\exp\left(-\frac{2nt^2}{\Delta^2}\right), \qquad t = \Delta\sqrt{\frac{\log\frac{2}{\delta}}{2n}}$$

At $n = 1000$ and $\delta = 0.05$ that is $\pm 4.3$ points rather than $\pm
3.9$. The difference is small, which is typical: these bounds are logarithmic
in the confidence level, so tightening confidence is cheap.

Note that this is itself a union bound over two events. You have now used it
twice.
