# Soft inductive biases

Module 1 ended on a picture: a large hypothesis space with a graded preference
over it. This module makes that precise, and it needs exactly one piece of
Bayesian vocabulary to do it. That piece is worth the page it costs, because
it turns out to be the same object three more times before the course ends.

## The one Bayesian idea you actually need

**Every penalty term you have ever added to a loss is a prior.** Not
"analogous to" a prior — the same equation, rearranged.

Start with squared error plus weight decay, the most ordinary objective in
machine learning:

$$\mathcal{L}(w) = \sum_i (y_i - f_w(x_i))^2 + \lambda \|w\|^2$$

Now write down a probability model instead. Say the observations are the true
function plus Gaussian noise of variance $\sigma^2$, and say that before
seeing any data you expect each weight to be small — concretely, each $w_j$
is Gaussian with mean zero and variance $\tau^2$. Then ask for the most
probable $w$ given the data.

> **Derivation (a penalty is a prior):** Bayes' rule says the posterior is
> proportional to likelihood times prior,
>
> $$p(w \mid \mathcal{D}) \;\propto\; p(\mathcal{D} \mid w)\, p(w)$$
>
> Maximizing that is the same as maximizing its logarithm, which turns the
> product into a sum. The Gaussian likelihood contributes
>
> $$\log p(\mathcal{D} \mid w) = -\frac{1}{2\sigma^2}\sum_i (y_i - f_w(x_i))^2 + \text{const}$$
>
> and the Gaussian prior contributes
>
> $$\log p(w) = -\frac{1}{2\tau^2}\|w\|^2 + \text{const}$$
>
> Adding them and multiplying by $-2\sigma^2$ turns the maximization into a
> minimization and clears the first denominator:
>
> $$\sum_i (y_i - f_w(x_i))^2 + \frac{\sigma^2}{\tau^2}\|w\|^2$$
>
> which is the objective we started with, with
>
> $$\boxed{\;\lambda = \frac{\sigma^2}{\tau^2}\;}$$

**Key idea:** $\lambda = \sigma^2/\tau^2$ is not a curiosity. It says your
regularization strength is a statement about two physical quantities — how
noisy you think the data is, and how large you think the weights should be.
Noisier data means more regularization. Believing in larger weights means
less. If you have ever tuned $\lambda$ by grid search without knowing what
value to expect, this gives you the prior you were missing.

And it reframes the whole subject. A penalty does not remove any weight
vector from consideration; it makes some more expensive than others. That is
a *preference over an unrestricted space*, which is exactly the middle panel
of module 1's figure.

## Why a preference is enough to beat overfitting

One more consequence, stated rather than derived, because it explains the
puzzles and costs one paragraph.

A parameter the data does not constrain **costs nothing**. If the data has
nothing to say about $w_{37}$, its posterior is just its prior — the data
neither narrowed it nor moved it — and it contributes no penalty to any
sensible measure of model complexity. Adding parameters that the data ignores
is free.

That is the entire resolution of puzzle 2. A model with ten million
parameters and fifty thousand data points is not a model with ten million
things to get wrong; it is a model with as many effective parameters as the
data can pin down, and the rest are along for the ride. Module 6 turns that
sentence into a number you can compute.

**Aside — the argument this course states but does not compute.** The full
Bayesian machinery goes further. The *marginal likelihood* is the probability
a model assigns to the data after averaging over the prior rather than
fitting to it, and because it is a probability distribution over datasets, it
must sum to one across every dataset the model could produce:

$$\sum_{\mathcal{D}} p(\mathcal{D} \mid \mathcal{M}) = 1$$

That conservation law is the whole thing. A model has one unit of
probability to spread, so widening the set of datasets it can explain
necessarily thins the mass on any particular one — including yours.

![Probability over datasets for three models: a rigid one concentrating mass on a narrow set, a flexible one spreading it thin, and an intermediate one, with a particular observed dataset marked](/courses/generalization/occam-evidence.svg)

**A model that can explain anything explains nothing well, and nobody put
that in.** It falls out of normalization. It is the most elegant idea in the
paper this course follows, and the reason it gets one page rather than three
modules is that outside Gaussian-process work almost nobody computes a
marginal likelihood on a real model. Know the argument; do not expect to run
it.

## Two ways to build in a belief

Suppose you believe images should be classified the same way whether the
object sits on the left or the right of the frame — **translation
equivariance**.

**The restriction route.** Start from a fully connected network and delete
things until the belief is enforced structurally. Force distant pixels not to
interact directly. Force the weights at every spatial position to be the same.
What you get is a convolutional network, and it is *incapable* of violating
translation equivariance because the parameters to violate it no longer exist.

**The preference route.** Keep the fully connected network, and add a penalty:
one term on the magnitude of any weight a convnet would not have, another on
the difference between weights a convnet would tie together. Turn the penalty
up and you approach a convnet; turn it down and you approach an MLP.

Both encode the same belief. They differ in what happens when the belief is
slightly wrong.

**Definition (restriction bias):** a hard constraint on the hypothesis space
— some functions are removed entirely.

**Definition (soft inductive bias):** a preference ordering over a hypothesis
space that is left intact — some functions are more expensive than others, but
nothing is ruled out.

![Three hypothesis spaces: a large one with uniform preference, a large one with graded preference, and a small restricted one](/courses/generalization/soft-vs-hard-bias.svg)

## Why the middle panel is the one you want

Take the three panels one at a time.

**Large space, no preference.** Many solutions fit the training data and
nothing distinguishes them, so training returns an arbitrary one. Most of them
are bad. This is the situation the classical warnings are about, and the
warnings are right about *this* case.

**Small space.** You cannot land on a bad solution because you removed them.
You also removed the good solution if reality did not match your constraint,
and you will never find out — the model will just be mediocre, and you will
attribute it to something else.

**Large space, graded preference.** You can represent the unusual case if the
data demands it. Absent such a demand you fall back to something simple. This
strictly dominates the small space: it contains everything the small space
contained, plus an escape hatch, and the escape hatch costs data rather than
correctness.

**Key idea:** the usual framing is a trade-off — more flexibility, weaker
inductive bias, pick a point on the curve. That framing is wrong, and this is
the paper's central claim. Flexibility and inductive bias are *different axes*.
You can increase both, and the best models do.

## The evidence that this is not just theory

**Residual pathway priors.** Finzi et al. (2021) built exactly the soft
version of a symmetry constraint. On data that really had the symmetry, the
soft model matched the hard-constrained one — it learned near-perfect
equivariance from very little data, because the symmetry was cheap and the
data confirmed it. On data with only approximate symmetry, or none, the soft
model **substantially beat** the constrained one. The constraint had nowhere
to go; the preference did.

**Trained vision transformers can be more translation equivariant than
convnets.** Gruver et al. (ICLR 2023) measured learned equivariance across
hundreds of pretrained models and found exactly this, along with equivariance
rising with size and accuracy regardless of architecture. This sounds
impossible: a convnet is architecturally equivariant and a transformer is not.
The resolution is that convnets are equivariant *in principle* and break it in
practice through aliasing in downsampling and pointwise nonlinearities, while
a transformer can learn the symmetry from data. Reading that as a bias toward
compressible solutions at work is this course's interpretation; the
measurement itself shows only that learned equivariance can beat the
built-in kind. The hard constraint was not as hard as advertised, and the soft one
was not as soft.

**The history of architecture.** Hand-crafted features gave way to
domain-specific architectures — CNNs for images, RNNs for sequences — which
gave way to transformers for everything. Each step removed hard constraints
and, on enough data, improved results. That is the trend line, and it runs
exactly opposite to the "specialize your assumptions" advice that the no-free-lunch
theorems are usually taken to imply.

## Where the preference lives

Soft biases do not only come from penalty terms. It is worth being able to
spot all the places one can hide, because most of yours are not written down
anywhere.

| Mechanism | The preference it expresses |
|---|---|
| L2 weight decay | small weights |
| L1 / Lasso | few nonzero weights |
| An order-dependent prior | low-frequency functions |
| Early stopping | functions reachable quickly from initialization |
| Data augmentation | functions invariant to the augmentations |
| Dropout | functions not relying on any single unit |
| Initialization scale | functions near the initial one |
| Choice of optimizer | whichever minimum that optimizer drifts toward |
| **Overparametrization** | **simple functions — see module 6** |

The last row is the one that surprises people, and it is the subject of the
back half of the course. Adding parameters is not a neutral act that merely
enlarges the space; it changes the *relative volume* of good and bad
solutions inside it, and it changes it in the helpful direction.

**Pitfall:** because most of these are implicit, it is easy to believe you
have no inductive bias. You always have one. A model trained with Adam from a
particular initialization for a particular number of steps has an extremely
specific preference over interpolating solutions — you simply did not choose
it deliberately and cannot write it down. "Let the data speak" is not an
option; the only choice is whether your bias is deliberate.

## What this buys you in practice

**A decision rule for constraints.** When you are tempted to hard-code a
structural assumption, ask two questions:

1. *How confident am I that this is exactly true?* Not approximately — exactly.
   Molecules really are rotation invariant. Your users' text really is not
   perfectly exchangeable.
2. *How much data do I have?*

Hard constraints win when the assumption is exact **and** data is scarce — the
constraint buys sample efficiency you cannot otherwise afford. Soft biases win
otherwise, and the crossover comes earlier than intuition suggests. If you
find yourself writing "approximately" or "usually" while describing the
assumption, that is the tell: encode it as a preference.

**A cheaper alternative to architecture search.** Rather than sweeping over
model sizes, take the largest model you can afford to train and put your
effort into the prior — the regularization, the augmentations, the
parametrization. Sweeping model size under a bad prior is work that a better
prior makes unnecessary.

**A diagnosis for "my big model underperforms my small one."** That is
supposed to be impossible if the big model contains the small one as a special
case — and it usually does, architecturally. So the problem is nearly always
that enlarging the model changed the effective prior. Widening a layer with
fixed initialization variance changes the function-space prior; adding depth
changes it more. The fix is to correct the prior, not to shrink back. This is
what µP and other scaling parametrizations are for: they adjust
initialization and learning rates with width precisely so that the prior over
*functions* stays put as the parameter count grows.

**A sharper reading of papers.** When a paper reports that a constrained model
beats an unconstrained one, check the dataset size. Very often the finding is
"at this scale, the constraint pays", which is a different and much weaker
claim than "this constraint is correct" — and it frequently reverses one
order of magnitude later.

## What is still missing

Everything so far has been intuition plus small experiments. Intuition is
worth having, but the paper's stronger claim is that these phenomena are
*formally characterized* by generalization bounds that predate deep learning.

To get there we need two tools: a way to say how close an average is to its
expectation (module 3), and a way to handle the fact that you chose your
hypothesis after seeing the data (module 4). With those, "flexible space plus
simplicity preference" stops being a story and becomes a theorem.
