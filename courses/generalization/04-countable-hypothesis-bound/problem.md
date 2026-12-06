# The countable hypothesis bound, derived

This is the module the course exists for. Everything before it was
preparation; everything after is consequence.

The result is a generalization guarantee that **does not care how large your
hypothesis space is**. It applies to a deterministically trained network with
a billion parameters, it can be computed in an afternoon, and the whole proof
is fifteen lines using only the two tools from module 3.

## The problem with what we have

Module 3 gave us, for a single fixed hypothesis $h$, with probability
$1 - \delta$:

$$R(h) \le \hat{R}(h) + \Delta\sqrt{\frac{\log\frac{1}{\delta}}{2n}}$$

and it emphasized: **fixed before you look at the data**.

Your trained model is not that. It was selected precisely because it does
well on the training set. $\hat{R}(h^*)$ is the *minimum* over everything the
optimizer considered, and a minimum of many noisy estimates is systematically
optimistic. The inequality does not apply.

## Attempt one: the plain union bound

Module 3 already showed the repair for finitely many hypotheses. If you want
the bound to hold simultaneously for all $h \in \mathcal{H}$, give each a
failure budget of $\delta/|\mathcal{H}|$. Then whichever one you pick after
seeing the data is covered, because the guarantee covers all of them at once:

$$R(h) \le \hat{R}(h) + \Delta\sqrt{\frac{\log|\mathcal{H}| + \log\frac{1}{\delta}}{2n}}$$

Correct, and useless. A network with $d$ float32 parameters has
$|\mathcal{H}| = 2^{32d}$, so $\log|\mathcal{H}| = 32d\log 2$. For a million
parameters and $n = 50{,}000$, the penalty term comes to 14.9 — against a 0/1
loss that cannot exceed 1. Vacuous by a factor of fifteen.

**Pitfall:** this is the step where most treatments stop, conclude that
hypothesis-space size is what matters, and derive the "keep your model small"
advice. The rest of this module is about why that step is a choice rather than
a necessity.

## The idea

Here is the whole insight, and it is worth sitting with before the algebra.

The union bound required each hypothesis's failure probability to sum to
$\delta$. **It did not require them to be equal.**

Splitting the budget evenly, $\delta/|\mathcal{H}|$ each, is one way to make
them sum to $\delta$. It is also the *worst* way if you have any opinion about
which hypotheses matter. Spend more of the budget on hypotheses you think are
plausible and less on ones you do not, and the plausible ones get a tighter
guarantee.

A set of non-negative numbers summing to one is a **probability
distribution**. So: give hypothesis $h$ a failure budget of $P(h)\,\delta$,
where $P$ is any distribution over $\mathcal{H}$ fixed before seeing the data.

That distribution is a prior — the same object from module 2, where it was a
penalty term in disguise. It re-enters here for a completely different
reason, as a way of dividing a failure budget, and that it is the same object
is the deep fact connecting the two halves of this course.

## The derivation

Everything needed is now on the table.

> **Derivation (the countable hypothesis bound):** Let the loss $R(h, x)$ lie
> in an interval of width $\Delta$, let $\mathcal{H}$ be countable, and let
> $P$ be a distribution over $\mathcal{H}$ chosen without looking at the data.
>
> **Step 1 — Hoeffding, per hypothesis.** For any *fixed* $h$ and any
> $t > 0$,
>
> $$\Pr\left[R(h) \ge \hat{R}(h) + t\right] \le \exp\left(-\frac{2nt^2}{\Delta^2}\right)$$
>
> **Step 2 — choose a different $t$ for each hypothesis.** Nothing forces one
> $t$ for all of them. Pick $t(h)$ so that $h$'s failure probability is
> exactly its share of the budget:
>
> $$\exp\left(-\frac{2n\,t(h)^2}{\Delta^2}\right) = P(h)\,\delta$$
>
> Solve for $t(h)$, exactly as in module 3 but with $P(h)\delta$ in place of
> $\delta$:
>
> $$t(h) = \Delta\sqrt{\frac{\log\frac{1}{P(h)\delta}}{2n}} = \Delta\sqrt{\frac{\log\frac{1}{P(h)} + \log\frac{1}{\delta}}{2n}}$$
>
> using $\log\frac{1}{ab} = \log\frac1a + \log\frac1b$.
>
> **Step 3 — union bound over everything.** Let $A_h$ be the bad event that
> $R(h) \ge \hat{R}(h) + t(h)$. The probability that *any* hypothesis fails:
>
> $$\Pr\left[\bigcup_{h \in \mathcal{H}} A_h\right] \le \sum_{h \in \mathcal{H}} \Pr[A_h] \le \sum_{h \in \mathcal{H}} P(h)\,\delta = \delta \sum_{h} P(h) = \delta$$
>
> The last step is the trick paying off: the budgets were *defined* as shares
> of a distribution, so they sum to exactly $\delta$.
>
> **Step 4 — conclude.** With probability at least $1 - \delta$, *no*
> hypothesis fails its own bound. In particular the one your optimizer
> returned does not fail — and it does not matter that it was chosen using the
> data, because the guarantee already covers every hypothesis at once. $\square$

$$\boxed{\;R(h) \;\le\; \hat{R}(h) \;+\; \Delta\sqrt{\frac{\log\frac{1}{P(h)} + \log\frac{1}{\delta}}{2n}}\;}$$

**Key idea:** look at what is *absent*. There is no $|\mathcal{H}|$. The
penalty depends only on the prior weight of the hypothesis you actually
returned. Enlarge the hypothesis space by a factor of a trillion and, provided
you still return an $h$ with the same $P(h)$, **the bound does not change at
all**.

That is the formal version of "flexible space plus simplicity preference",
and it is why this framework describes benign overfitting while Rademacher
complexity cannot.

## Reading the bound

Three terms, and each has a plain-language name.

$$\underbrace{R(h)}_{\text{what you want}} \le \underbrace{\hat{R}(h)}_{\text{training loss}} + \underbrace{\Delta\sqrt{\frac{\log\frac{1}{P(h)} + \log\frac{1}{\delta}}{2n}}}_{\text{complexity}}$$

The middle term rewards fitting. The right term rewards being *a priori
likely*. Minimizing the sum is the recipe: **fit the data with something your
prior already liked.**

The quantity $\log\frac{1}{P(h)}$ deserves its own name. In information
theory, the optimal code for a distribution $P$ assigns $\log_2\frac{1}{P(h)}$
bits to outcome $h$ — rare things get long codes, common things short ones.
So:

$$\log \tfrac{1}{P(h)} = \text{the number of nats needed to describe } h \text{ under } P$$

Which turns the bound into a slogan you can hold onto:

$$\textbf{Expected Risk} \;\le\; \textbf{Empirical Risk} \;+\; \textbf{Model Compressibility}$$

![Block diagram of the bound: description length, confidence and sample size feed a square-root term, which is added to the measured training loss to give the bound on expected risk](/courses/generalization/bound-anatomy.svg)

Drawn out as a wiring diagram, the practical content is easier to see. Two of
the four inputs are handed to you — you do not get to choose your sample size
at bound-computing time, and the confidence level barely matters because it
sits inside a logarithm. The two that are yours pull in opposite directions,
and every method in this course is a different bet about how to trade them.

## From a prior to a filesize

We would like to plug in a prior that favours simple hypotheses without having
to specify one by hand. There is a canonical choice.

**Definition (Solomonoff prior):** $P(h) = 2^{-K(h)}/Z$, where $K(h)$ is the
**Kolmogorov complexity** of $h$ — the length in bits of the shortest program
that outputs it — and $Z \le 1$ is a normalizer.

This assigns exponentially more weight to hypotheses with shorter
descriptions: the formal statement of Occam's razor. Substituting it,

$$R(h) \le \hat{R}(h) + \Delta\sqrt{\frac{K(h)\log 2 + \log\frac{1}{\delta}}{2n}}$$

Now the objection: $K(h)$ is uncomputable. No algorithm finds the shortest
program.

**It does not need to be computed — only upper bounded.** The bound has $K(h)$
in the numerator, so any upper bound on $K(h)$ gives a valid, if looser,
generalization bound. And an upper bound is easy: **any program that outputs
$h$ is an upper bound on the shortest one.** A compressed model file, plus the
decompressor, is such a program.

So the recipe becomes concrete:

1. Train a model however you like, with any optimizer. Get $h^*$.
2. Measure $\hat{R}(h^*)$ — the training loss.
3. Compress the weights and measure the **filesize** in bits. That is
   $C(h^*) \ge K(h^*)$.
4. Substitute.

Four steps, no theory required at the point of use. That is module 5.

**Key idea:** "how well does it generalize" has been converted into "how well
does it zip". Not as an analogy — as a theorem. A large model that fits the
data and compresses well is *provably* going to generalize, and if your
100M-parameter checkpoint gzips to 8MB then 8MB is the number that enters the
bound, not 100M.

This is also why these bounds can get **tighter** for larger models, which
sounds impossible until you see the mechanism: larger models often compress
better, because they find flatter, more redundant solutions. Module 6
explains why.

## Objections, answered

These are the standard misconceptions, and knowing the answers is most of
what it takes to read this literature.

**"PAC-Bayes only applies to stochastic models."** PAC-Bayes bounds the
expected risk of a *distribution* $Q$ over hypotheses, with a penalty
$\mathrm{KL}(Q\|P)$. Take $Q$ to be a point mass on your one trained model.
The KL of a point mass against $P$ is just $\log\frac{1}{P(h^*)}$ — the
cross-entropy term, with a zero entropy term — which recovers the bound above.
A point mass is a legal distribution. And the countable hypothesis bound, derived here, never
mentioned $Q$ at all.

**"It cannot apply to continuous parameters."** Your network is a program on a
computer. Its weights are floats with finitely many values. The hypothesis
space is finite — astronomically large, but finite and therefore countable.

**"Then it must be loose, because there are so many float vectors."** Count
the hypotheses if you like; the bound does not. It depends on $P(h^*)$, not
$|\mathcal{H}|$. This is the entire point.

**"The bounds get loose as models grow."** Some do — any bound with an
explicit parameter-count term will. These do not, and the recent ones get
*tighter* with scale.

**"$K(h)$ is uncomputable, so this is theoretical."** Upper bounded by
filesize, as above. And the **invariance theorem** says the choice of
programming language changes $K$ by at most the length of a compiler between
them — kilobytes, against models of megabytes. Complexity is close to an
absolute property.

**"The prior has to be right."** No. Nothing in the derivation assumed the
prior generated the data, contains the truth, or is the one your model was
trained with. It is a budget-splitting device. A badly chosen prior puts its
budget on hypotheses you do not return, which makes $\log\frac{1}{P(h^*)}$
large and the bound loose. Loose, not wrong.

That last one is worth dwelling on, because it is what makes these bounds
usable. You do not have to defend your prior philosophically. You only have to
accept a weaker guarantee if it is bad.

## What this buys you in practice

**Compressibility is a generalization diagnostic you can measure today.**
Take two checkpoints with the same training loss, gzip both, and prefer the
smaller. That is not a heuristic — it is the bound, and the comparison costs
one shell command.

**Quantization and distillation are evidence, not just efficiency wins.** If
your model still hits its training loss after being quantized to 4 bits, you
have demonstrated a much shorter description of the same hypothesis, and the
bound tightens accordingly. The compression you did for deployment reasons is
also telling you something true about generalization.

**Stop reporting parameter counts as complexity.** Report the compressed
size, or at least know that it is the quantity theory cares about. Two models
with identical parameter counts can differ by an order of magnitude in
compressed size, and that difference is the one that predicts test error.

**A concrete sense of the numbers.** Lotfi et al. (2022) bounded a
compressed CIFAR-10 convolutional network's error at 16.6% with 95%
confidence — a guarantee, not a measurement. That figure uses a
*data-dependent prior*, built from part of the training set and evaluated on
the rest (the theory page explains why that is legitimate); with a prior fixed
before seeing any data, the same paper's bound is 58.2%. Later work extended
non-vacuous bounds to LLMs, up to LLaMA2-70B. These are not toy results,
and anyone who tells you generalization bounds are always vacuous is working
from a decade-old picture.

## Where this leaves the three puzzles

**Benign overfitting.** The bound has no term penalizing the ability to fit
noise. A model that fits real labels *and compresses* gets a good bound; the
same model fitting random labels does not compress — random labels are
incompressible, so $K(h)$ is huge — and gets a bad one. The framework
distinguishes the two cases, which is exactly the test Zhang et al. proposed
and expected nothing to pass.

**Overparametrization.** No $|\mathcal{H}|$ appears. Parameters are free
unless they make your model harder to describe.

**Double descent.** In the second descent, all models fit the data equally
well, so $\hat{R}$ is fixed. *If* bigger models compress better,
$\log\frac{1}{P(h)}$ falls, so the bound falls, and the second descent reads
as the complexity term decreasing while the fit term stays put. That is a
bound that can track the curve, not a proof of what causes it; other accounts,
such as the variance of the minimum-norm interpolant blowing up near the
interpolation threshold, describe the same shape.

That third explanation is a claim about what happens to compressibility as
models grow. Module 6 makes it precise.
