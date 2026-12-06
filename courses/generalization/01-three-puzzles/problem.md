# Three things that are supposed to be impossible

Here is a claim you have probably absorbed from somewhere, and which sounds
obviously true:

> If a model can memorize random noise, it is too flexible, and it will
> overfit your real data.

It is the reasoning behind every "keep the model small" instinct you have. It
is why the classic curve of test error against model size is drawn as a U:
too simple and you underfit, too complex and you overfit, and somewhere in the
middle is the sweet spot you are meant to find with a validation set.

That claim is false. Not *subtly* false — a modern language model can memorize
a training set of pure noise, and the same architecture trained on real text
generalizes fine. Something is wrong with the reasoning, and this course is
about what.

## The paper this course is built around

Andrew Gordon Wilson's 2025 position paper, *Deep Learning is Not So
Mysterious or Different*, makes an argument that is unusual for a theory
paper: its claim is that **nothing needs rethinking**. The phenomena people
point to as evidence that deep learning broke generalization theory are

- reproducible with models far simpler than neural networks — a polynomial
  will do;
- intuitively explainable in a sentence; and
- formally described by frameworks that have existed since the 1980s and 90s.

That is a strong claim, and it is not the consensus. The paper it is arguing
against — Zhang et al., *Understanding deep learning requires rethinking
generalization* — is one of the most cited papers in machine learning, and
five years later its authors published a follow-up saying they still thought
so.

You do not need to pick a side to get value from this. The useful part is that
settling the argument requires learning a specific, small, portable set of
tools, and those tools are worth having regardless of who is right.

**Key idea:** the whole course reduces to one sentence, which will not mean
much yet and should mean a lot by the end. *Take a flexible model that could
represent almost anything, and give it a preference for simple explanations.*
Everything below is a consequence.

## Puzzle 1: benign overfitting

Take a neural network. Take CIFAR-10, an image dataset with ten classes.
Now **throw away the labels and replace them with random ones** — a picture of
a cat is now labelled "truck", and so on. Train.

The network fits it. Training error goes to zero. It has memorized 50,000
arbitrary image-to-label assignments, which means the model class is
expressive enough to represent a function with no structure in it whatsoever.

Now train the *same architecture* on the real labels. It generalizes: the
small Inception network in Zhang et al. reached 86–89% test accuracy (85.8%
with no augmentation or weight decay at all, 89.3% at best), against the 10%
of chance.

This is **benign overfitting**: the model is *capable* of overfitting, and
demonstrably so, but it does not overfit when the data has structure. The old
reasoning says capability to memorize noise implies overfitting on real data.
The experiment says otherwise.

> **Try it first (before reading on):** what is the hole in the old reasoning?
> You do not need any theory to spot it — just be precise about what "the model
> can fit noise" actually tells you.
>
> **Answer:** it tells you the model *can represent* a noise-fitting function.
> It says nothing about whether training will *choose* one. Those are different
> claims, and the old reasoning silently treats them as the same. A hypothesis
> space is a set of functions; training picks one element of that set. If the
> picking is biased toward simple elements, the existence of horrible elements
> in the set is irrelevant — they never get chosen when a simple one fits.
>
> This gap between "what the model *could* express" and "what training
> *actually picks*" is the single most important distinction in the course. Two
> of the three classical frameworks you will meet — VC dimension and Rademacher
> complexity — measure only the first, which is exactly why they cannot explain
> any of this.

## Puzzle 2: overparametrization

A ResNet trained on CIFAR-10 might have 10 million parameters and see 50,000
images. That is 200 parameters per training example.

Every piece of classical intuition says this should be hopeless. Fitting a
10-parameter model to 5 data points — 2 parameters per example — is a
punchline; this is 200 per example, a hundred times worse. And yet it works, and in general **making the model bigger keeps
making it better** — the defining practical fact of the last decade.

The uncomfortable part is not that it works. It is that it kept working long
after it "should" have stopped.

## Puzzle 3: double descent

This one is the strangest, because it is the classical picture and its own
contradiction stitched together.

Plot test error against model size. At first you see exactly the textbook U:
error falls as the model gets useful, then rises as it starts to overfit. The
peak of that rise lands right around where the model has just enough capacity
to fit the training set exactly — the **interpolation threshold**.

Then you keep going. And the error comes *back down*, often below the best
value in the classical regime.

![Test error against parameter count on a log-log scale: a classical descent, a sharp spike at the interpolation threshold, and a second descent going well below the classical best](/courses/generalization/double-descent.svg)

That curve is not from a neural network. It is ordinary least squares on
made-up features, and you will produce it yourself in module 7 — which is the
point, because whatever explains it cannot be something exotic about deep
learning.

So flexibility hurt, and then more flexibility helped. Both increases were the
same intervention. That is what needs explaining, and any story that says
"more capacity causes overfitting" cannot explain it, because it predicts only
the first half.

**Pitfall:** it is tempting to read the second descent as "the model has
started underfitting again, so adding capacity helps again." That is not it.
Everywhere in the second descent, training error is *already zero* — every one
of those models fits the training data perfectly. Flexibility cannot be what
improves them, because they are all equally flexible in the only sense that
matters here: they all interpolate. Something *other* than capacity is
changing as the model grows, and naming it is the job of module 6.

## The shape of the answer

All three have the same resolution, and it has two halves.

**Half one: stop measuring the size of the hypothesis space.** The set of
functions your model *could* represent is the wrong thing to count. What
matters is which functions are *a priori likely* — which ones training will
reach for first. A framework that only counts the size of the set will
mispredict every phenomenon above. A framework that weights the elements will
get all three right.

**Half two: a flexible model with a preference for simplicity is not a
contradiction.** You can have both, and having both is strictly better than
having a small model. This is the **soft inductive bias** idea, and it is the
spine of the course:

![Three ways to organize a hypothesis space: a large one with no preferences, a large one with graded preferences, and a small restricted one](/courses/generalization/soft-vs-hard-bias.svg)

A restricted model cannot overfit, but it also cannot represent anything your
restriction ruled out — and reality rarely respects your restriction. A
flexible model with graded preferences can represent the unusual case when the
data demands it, and otherwise falls back to something simple.

## Why a polynomial is going to do all the work

The paper's rhetorical move, which this course copies, is to reproduce every
"deep learning mystery" on a model you can write in four lines of numpy.

The workhorse is a polynomial of order 150 — that is, $f(x) = \sum_{j=0}^{150}
w_j x^j$ — with one twist: the coefficients are penalized *more the higher
their order*. The loss is

$$\mathcal{L}(w) = \underbrace{-\log p(y \mid f(x, w))}_{\text{fit the data}} + \underbrace{\sum_j \gamma^{\,j} w_j^2}_{\text{prefer low order}}, \qquad \gamma > 1$$

Read the second term carefully, because it is doing all the work and it is not
standard practice. Ordinary weight decay penalizes $\sum_j w_j^2$ — every
coefficient equally. Here the penalty on $w_j$ grows *geometrically* with $j$,
so $w_{100}$ is punished astronomically harder than $w_2$.

That single change turns a 150-parameter model into one that:

- fits a straight line with a straight line, using $w_j \approx 0$ for
  $j \ge 2$, because that is the cheapest way to fit it;
- fits genuinely wiggly data by reaching for as many higher-order terms as it
  needs;
- fits **pure noise** perfectly, by reaching for all of them.

That is benign overfitting, in a model with no layers, no nonlinearity, no
SGD, and no mystery.

**Key idea:** the model did not become less expressive. It kept every one of
its 151 coefficients. What changed is that the coefficients are no longer
*equally preferred* — and a preference ordering over an unrestricted space is
exactly what "soft inductive bias" means.

## What this course covers, and what it skips

The paper covers more ground than is useful to you. Here is the filter: keep
what is **mathematically load-bearing and portable** — things you will meet
again in other papers, other courses, and your own work. Skip what is
specific to the argument.

**Kept, because it is everywhere:**

| Topic | Where else you will meet it |
|---|---|
| A penalty is a prior | Weight decay, MAP estimation, reading any Bayesian paper |
| Hoeffding's inequality and the union bound | Every concentration argument in learning theory; A/B tests; bandits |
| Compression as complexity | MDL, Kolmogorov complexity, scaling-law analyses |
| Eigenvalue spectra and effective dimension | PCA, Hessians, LoRA rank, curvature, optimizer design |
| Minimum-norm solutions | Ridge regression, pseudoinverses, implicit regularization |
| Paired comparison and power | Every eval you will ever run |

**Skipped on purpose:** the marginal likelihood as a computation, Occam
factors, the Laplace approximation, mode connectivity, the detailed
representation-learning argument, and the sociology of who said what first.
Those are the parts of the paper that are position rather than portable
mathematics. You will meet the *idea* behind the marginal likelihood in
module 2 in one page, because it is worth having; you will not compute one,
because outside of Gaussian-process work nobody does.

## How each module ends

Every reading module in this course closes with a section called **What this
buys you in practice**. The theory here is genuinely beautiful and genuinely
abstract, and abstract-and-beautiful is how good ideas get read once and never
used. So each one gets cashed out into something concrete: a decision you make
differently, a number you can now compute, or a habit that changes.

For this module, the practical payoff is a diagnostic you can apply
immediately.

## What this buys you in practice

**Stop using "can it fit noise?" as a red flag.** It is not evidence of
anything. If you want to know whether a model is going to overfit *your* data,
the useful experiment is the one Zhang et al. ran and then drew the wrong
conclusion from: train on real labels and on shuffled labels, and compare. A
model that fits both *equally easily* is not being guided by structure in your
data. A model that finds the real labels much easier — lower loss, faster
convergence, smaller weights, a smaller saved file — is telling you its biases
are aligned with your problem. The *gap* is the signal, not the ability.

**Stop treating parameter count as complexity.** You will see in module 6 that
a bigger network can be *simpler* by every measure that predicts
generalization — flatter, more compressible, fewer effective dimensions. If
you are choosing between a 10M-parameter model and a 100M-parameter model, the
parameter count tells you about memory and latency. It does not tell you which
will generalize better, and it frequently points the wrong way.

**When you reach for a constraint, ask whether a preference would do.** Hard
constraints — a convolutional architecture, a fixed feature set, a
low-dimensional model — buy data efficiency at the price of being wrong when
reality does not match the constraint. A soft version of the same bias usually
costs a little more data and is far more forgiving. Vision transformers beating
CNNs given enough data is exactly this trade playing out, and module 2 makes
the decision rule explicit.
