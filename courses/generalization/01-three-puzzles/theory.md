# Why the old frameworks miss

The overview said that VC dimension and Rademacher complexity cannot explain
benign overfitting. That is a strong claim about two of the most celebrated
results in learning theory, so it is worth seeing precisely *why* — not as
trivia, but because the reason is the same reason the newer frameworks work.

## VC dimension

The **VC dimension** of a hypothesis space $\mathcal{H}$ is the largest number
$d$ such that there exists *some* set of $d$ points that $\mathcal{H}$ can
label in all $2^d$ possible ways. If a model class can produce every possible
labelling of some 5 points, but no set of 6, its VC dimension is 5.

"Shattering" is the jargon for that: $\mathcal{H}$ shatters a set of points if
it can realize every labelling of them.

The classical generalization bound built on it says, roughly, that the gap
between training and test error shrinks like $\sqrt{d_{\text{VC}}/n}$ for $n$
data points. Small VC dimension, small gap. Good.

**Now apply it to a network that memorizes random CIFAR labels.** That
experiment is a direct demonstration that the network shatters 50,000 points.
So $d_{\text{VC}} \ge 50{,}000 = n$, the bound becomes $\sqrt{n/n} = 1$, and it
says the test error could be anywhere up to 100%. Which is true, and useless.

A bound that says "your error is at most 100%" is called **vacuous**. You will
see the word constantly; it means the bound is technically correct and carries
no information.

## Rademacher complexity

Rademacher complexity measures the same thing more smoothly. Take your $n$ data
points, throw away the labels, and assign each one a random $\pm 1$. Now ask:
how well can the best function in $\mathcal{H}$ correlate with that random
labelling, on average over the randomness?

$$\hat{\mathfrak{R}}_n(\mathcal{H}) = \mathbb{E}_{\sigma}\left[\sup_{h \in \mathcal{H}} \frac{1}{n}\sum_{i=1}^{n} \sigma_i \, h(x_i)\right], \qquad \sigma_i \in \{-1, +1\} \text{ uniformly}$$

Read it inside out. The $\sigma_i$ are the coin flips. The sum is the
correlation between the model's outputs and the coin flips. The $\sup$ picks
the single best function in the whole space for those particular flips. The
outer expectation averages over flips.

If $\mathcal{H}$ can fit any noise, the $\sup$ finds a function that matches
every $\sigma_i$, the correlation is 1, and $\hat{\mathfrak{R}}_n = 1$. Again:
vacuous.

**Notation (sup):** $\sup$ is "supremum", and for our purposes you can read it
as "maximum" — the largest value over the set. It is written $\sup$ rather than
$\max$ because for infinite sets the largest value may be approached without
being attained. It does not change how you read the formula.

## The shared defect, stated precisely

Look at where $\mathcal{H}$ enters each definition:

- VC dimension: a property of $\mathcal{H}$ alone.
- Rademacher complexity: a $\sup$ over all of $\mathcal{H}$.

Neither expression contains any notion of *which* hypotheses are likely. Both
are governed by the worst element of the set. And the whole point of benign
overfitting is that the worst element of the set is not the one you get.

**Key idea:** these frameworks answer "how bad could a member of this set be?"
The question you actually need answered is "how bad is the member my training
procedure returns?" Those come apart exactly when the training procedure has a
preference — which, for every model anyone actually uses, it does.

This is not a flaw in the theorems. They are correct, and when the hypothesis
space is genuinely small and unweighted they are the right tool. They are being
asked a question they were not built for.

## What a framework needs in order to work here

Whatever replaces them must let some hypotheses count for more than others.
That is the entire fix, and it is why the countable hypothesis bound in module 4
looks like this:

$$R(h) \le \hat{R}(h) + \Delta\sqrt{\frac{\log \frac{1}{P(h)} + \log\frac{1}{\delta}}{2n}}$$

You do not need to parse it yet. Notice only that a **prior** $P(h)$ appears
inside — a weighting over hypotheses — and that the penalty depends on
$P(h)$ for the *specific* $h$ you ended up with, not on the size of the space
it came from. Put a large hypothesis space in and nothing bad happens, as long
as the hypothesis you chose had reasonable prior weight.

That single structural difference is what makes the bound survive
overparametrization.

## A comparison table

| Framework | Measures | Handles a large $\mathcal{H}$? | Explains benign overfitting? |
|---|---|---|---|
| VC dimension | Largest shatterable set | No — grows with $\mathcal{H}$ | No |
| Rademacher complexity | Best correlation with noise | No — $\sup$ over $\mathcal{H}$ | No |
| Fat-shattering dimension | Shattering with a margin $\gamma$ | Partially | Rarely |
| Countable hypothesis bound | Prior weight of the chosen $h$ | **Yes** | **Yes** |
| PAC-Bayes | KL from prior to a posterior over hypotheses | **Yes** | **Yes** |

The last two are module 4. The rest you now know well enough to recognize and
to know why they are not the tool for this job.

## Some history, because it changes how you read the field

The phenomena in this course are routinely presented as discoveries of the
2010s. They are older than that, and knowing the dates is a useful corrective.

**Double descent: 1989.** Opper, Kleinz, Köhler and Kinzel described it, and
it appears again in Opper, Kinzel, Kleinz and Nehl (1990), LeCun et al.
(1991), and Bös et al. (1993). Belkin et al. (2019), which introduced it to
the modern community, even speculated about the "historical absence" of the
phenomenon — while demonstrating it on random feature models, random forests
and two-layer neural networks, which is itself evidence that it is not
specific to deep learning.

**Overparametrization: the 1990s.** David MacKay wrote in 1995 that "it is now
common practice for Bayesians to fit models that have more parameters than the
number of data points." Radford Neal's 1995 PhD thesis (published as a book in 1996) showed that a neural network
with *infinitely many* hidden units converges to a Gaussian process — a model
with infinitely many parameters that is best known for working well on *small*
datasets. Non-parametric methods are, definitionally, models whose parameter
count grows without bound, and that entire field predates deep learning.

**The bounds: 1984–1999.** Valiant's PAC framework is 1984. McAllester's
PAC-Bayes is 1999. The countable hypothesis bound you will derive in module 4
is in a standard textbook (Shalev-Shwartz & Ben-David, 2014, Chapter 7.3).

**Pitfall:** the point of this history is not that the modern papers are
worthless — they measured these effects at a scale and clarity that genuinely
changed the field's beliefs. The point is narrower and more useful to you:
when a paper opens by saying a phenomenon is inexplicable by existing theory,
that is a claim worth checking rather than accepting. It is frequently a claim
about which literature the authors read.

## A note on "the textbooks must be rewritten"

The paper's epigraph is that phrase, used sarcastically. Its position is that
the textbooks were mostly fine, and the problem is that different communities
— learning theory, Bayesian statistics, deep learning — stopped reading each
other.

There is a concrete example worth knowing, because you may have been taught
the wrong version. Bishop's *Pattern Recognition and Machine Learning* (2006),
the standard graduate text, argues in Chapter 3 that the Bayesian marginal
likelihood agrees with conventional model selection because it picks a
polynomial of *intermediate* order — not too simple, not too complex. The
familiar U-curve, confirmed by Bayesian machinery.

Wilson's paper argues this is an artifact of the prior Bishop chose. Bishop
used an isotropic prior over the coefficients — every coefficient equally
plausible a priori, the analogue of ordinary weight decay. Under that prior, a
high-order polynomial really is unlikely to have produced the data, and the
marginal likelihood correctly says so. Choose an **order-dependent** prior
instead, as Rasmussen and Ghahramani had already done in 2000, and the
marginal likelihood happily prefers an arbitrarily high-order model.

The conclusion flips on the prior alone, with the same data and the same
likelihood. That is the cleanest evidence there is that the U-curve is a
property of your assumptions rather than a law of nature.
