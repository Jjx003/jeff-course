# PAC-Bayes, and what the extra generality buys

The overview derived the countable hypothesis bound and noted that PAC-Bayes
is its generalization. This page makes that precise, because PAC-Bayes is the
name you will see in papers and the two are constantly conflated.

## The PAC-Bayes bound

Instead of returning one hypothesis, suppose you return a **distribution** $Q$
over hypotheses — you are willing to accept any sample from $Q$. Then, with
probability $1-\delta$ over the draw of the data, a standard form
(McAllester's) says

$$\mathbb{E}_{h \sim Q}[R(h)] \;\le\; \mathbb{E}_{h \sim Q}[\hat{R}(h)] \;+\; \sqrt{\frac{\mathrm{KL}(Q \,\|\, P) + \log\frac{n}{\delta}}{2(n-1)}}$$

Compare it to the countable hypothesis bound term by term:

| Countable hypothesis | PAC-Bayes |
|---|---|
| $R(h)$ for your one $h$ | $\mathbb{E}_{h\sim Q}[R(h)]$, averaged over $Q$ |
| $\hat{R}(h)$ | $\mathbb{E}_{h\sim Q}[\hat{R}(h)]$ |
| $\log\frac{1}{P(h)}$ | $\mathrm{KL}(Q\|P)$ |

Identical structure. Only the complexity term differs, and the two connect
immediately: for a point mass $Q = \delta_{h^*}$,

$$\mathrm{KL}(\delta_{h^*} \| P) = \underbrace{\log\tfrac{1}{P(h^*)}}_{\text{cross-entropy}} - \underbrace{0}_{\text{entropy of a point mass}}$$

so the countable hypothesis bound is the point-mass case of PAC-Bayes, up to
details of the constants.

## Why spreading $Q$ out helps

The interesting case is when $Q$ is *not* a point mass. Expand the KL again:

$$\mathrm{KL}(Q \| P) = \mathbb{E}_Q\!\left[\log \tfrac{1}{P(h)}\right] - \mathbb{H}(Q)$$

The first term is the average description length under the prior. The second
is the entropy of $Q$, and it is **subtracted**.

So if you are genuinely indifferent among a set of good solutions, $Q$ can
spread over them, its entropy rises, and the penalty falls. In coding terms:
if you do not care *which* element of $Q$ you get, you need not spend bits
specifying which one, and those bits come off the bound.

**Key idea:** vagueness is worth bits. A model you can describe as "anything
in this broad basin works" has a better guarantee than one requiring a precise
location. This is one way to make "flat minima generalize better" precise,
and it is the cleanest link between PAC-Bayes and the flatness literature —
flat means a wide $Q$ fits inside the low-loss region, which means high
entropy, which means a smaller penalty. It is not the last word on flatness:
raw sharpness measures depend on how the weights are parametrized, and Dinh
et al. (2017) showed that rescaling a ReLU network can make the same function
sit in an arbitrarily sharp minimum.

It is also why PAC-Bayes bounds are often computed by deliberately adding
noise to the weights: you are constructing a $Q$ with entropy, and measuring
how much perturbation the model tolerates before the training loss degrades.
Tolerance to weight noise is a measurable proxy for a tighter bound.

## What the bounds actually achieve

Some concrete results, so you have calibration:

| Result | Bound | Setting |
|---|---|---|
| Dziugaite & Roy (2017) | non-vacuous | MNIST, stochastic network, first modern result |
| Zhou et al. (2018) | non-vacuous | ImageNet, via compression |
| Lotfi et al. (2022) | 16.6% error | CIFAR-10, compressed convnet, data-dependent prior (58.2% with a data-independent one) |
| Lotfi et al. (ICML 2024) | non-vacuous | LLMs up to about 850 million parameters |
| Lotfi et al. (NeurIPS 2024) | non-vacuous | LLMs as large as LLaMA2-70B, via token-level martingale bounds |
| Finzi et al. (2025) | — | these bounds reproduce Chinchilla scaling laws |

The LLM results required real technical work beyond the derivation here: the
per-token loss is unbounded (Hoeffding needs boundedness), tokens within a
document are dependent (Hoeffding needs independence), and training is
stochastic. Each is addressed, and knowing they are the obstacles tells you
where to look if you read those papers.

**Pitfall:** "16.6% error" is a bound, not a measurement — the model's actual
error is lower. And it was obtained with a data-dependent prior, the
refinement in the next section; with a prior fixed before seeing any data, the
same paper's bound is 58.2%. The achievement is that it is non-vacuous on a
convolutional network trained on a real image benchmark. Non-vacuous
neural-network bounds are not themselves new — Langford & Caruana (2001)
computed them for tiny stochastic networks with two hidden units — but for
deep networks they were out of reach until Dziugaite & Roy (2017). Do not expect these bounds
to predict your test error; expect them to tell you which quantities control
it.

## One refinement worth knowing about

Published non-vacuous bounds are tighter than anything you would get from the
derivation above, and the single biggest reason is a **data-dependent prior**.

The prior must not depend on the data used to *evaluate* the bound. It may
depend on other data. So: split your training set, use the first part to build
a prior — for example, centred on a model trained only on that part — and
evaluate the bound on the second. The prior is then already close to where the
final model lands, $\mathrm{KL}(Q\|P)$ is small, and the bound tightens
dramatically. This is completely legitimate; the derivation only ever needed
$P$ to be independent of the evaluation sample.

If you read one of the papers in the table above and wonder how they got a
number that low, this is usually most of the answer.
