# Effective dimensionality

Module 2 claimed that a parameter the data does not constrain costs nothing.
Module 4's bound cares about description length rather than parameter count.
Twice now the same idea: **some parameters count and some do not.**

This module gives it a number you can actually compute from a trained model.

## The definition

**Definition (effective dimensionality):** for a symmetric matrix $A$ with
eigenvalues $\lambda_1, \dots, \lambda_d$ and a constant $\alpha > 0$,

$$N_{\text{eff}}(A) = \sum_{i=1}^{d} \frac{\lambda_i}{\lambda_i + \alpha}$$

Look at a single term. If $\lambda_i \gg \alpha$, the fraction is close to 1
and the direction counts. If $\lambda_i \ll \alpha$, it is close to 0 and the
direction does not. If $\lambda_i = \alpha$ it counts a half.

So $N_{\text{eff}}$ is **a soft count of the eigenvalues above $\alpha$**. Not
a hard threshold — the transition is smooth — but the same idea, and $\alpha$
sets where "large" begins.

**Key idea:** this is what "how many dimensions does this object really
occupy" means. The matrix might be $d \times d$, but if only 12 of its
eigenvalues are appreciable then it behaves like a 12-dimensional object, and
$N_{\text{eff}} \approx 12$ says so.

## Applied to the loss landscape

Take $A$ to be the **Hessian of the loss** at your trained parameters — the
matrix of second derivatives, whose eigenvalues are the curvatures along each
principal direction.

- A **large** eigenvalue means a sharp direction: move the parameters that way
  and the loss rises fast. The data pinned this direction down.
- A **small** eigenvalue means a flat direction: you can move a long way with
  almost no change in loss. The data had nothing to say about it.

So $N_{\text{eff}}$ of the Hessian counts **the number of parameters the data
actually determined**, as opposed to the number the model has.

And this is not a new idea wearing a new hat. It is module 2's claim made
quantitative: a direction the data did not pin down has a small eigenvalue,
contributes near zero to the sum, and costs nothing. Effective dimensionality
counts the directions that do cost something.

Two routes, from Bayesian model selection and from numerical linear algebra,
arriving at one matrix.

![Left: the eigenvalue spectrum of a 500-dimensional Gram matrix built from 100 data points, falling off a cliff at the hundredth eigenvalue. Right: the running soft count saturating at 100 while a plain count of directions keeps climbing](/courses/generalization/effective-dimension-spectrum.svg)

Here it is on a real spectrum, from the 500-parameter model you will build in
module 7. A hundred training points cannot constrain more than a hundred
directions, and the spectrum knows it: the eigenvalues drop thirteen orders of
magnitude between index 100 and index 101. The soft count reads that cliff and
stops at 100.00. The parameter count keeps climbing, and is wrong about the
model.

## Flat solutions, and what flatness is worth

Low effective dimensionality means **flat**: most directions barely change the
loss. Flatness has been associated with good generalization since Hinton and
van Camp in 1993, and there are several independent reasons why.

**Flat solutions compress.** If a parameter can move a long way without
hurting the loss, you do not need many bits to specify it. You could round it
aggressively, or describe it as "somewhere in this large region". By module 4,
fewer bits means a tighter bound.

**Flat solutions are barely moved by the data.** If the loss is flat along a
direction, the data had little to say about it, so it is close to where your
prior put it and costs almost nothing to specify. Module 2's claim again.

**Flat solutions admit a wider $Q$ in PAC-Bayes.** module 4's theory page:
spreading $Q$ over a basin raises its entropy, which is subtracted from the
KL, which tightens the bound. Flatness is exactly what makes a wide $Q$ fit.

Three arguments, one conclusion, and they are all versions of "you do not need
to say precisely where you are."

**Pitfall:** flatness measured by the Hessian is **not parametrization
invariant**. Dinh et al. (2017) showed you can rescale a network's weights —
multiply one layer by $c$ and the next by $1/c$ — to make a minimum
arbitrarily sharp while computing the identical function. So "flatter
generalizes better" cannot be a theorem in that form.

The practical reply is that the procedures we use are not parametrization
invariant either. SGD, $\ell_2$ regularization and a particular weight
parametrization all break the symmetry in the same direction, so the
correspondence holds in practice even though it is not a theorem. Worth
knowing so you are not surprised by the counterexample, and worth not
over-claiming.

## Why bigger models have *fewer* effective dimensions

Here is the result that resolves double descent.

Maddox et al. (2020) measured the effective dimensionality of the Hessian for
networks of increasing width, trained to convergence. **Larger models had
lower effective dimensionality.** More parameters, fewer of them determined by
the data.

Why should adding parameters make a model simpler? One proposed mechanism,
the one Wilson's paper argues for, is about **volume**.

Picture the set of parameter settings that fit the training data. Some are
sharp — isolated points where the loss is low but the neighbourhood is bad.
Some are flat — broad basins where a whole region works.

Now add a dimension. A sharp minimum stays roughly a point. A flat basin gains
an entire new direction of extent, so its volume grows by a factor
proportional to its width in that direction. Do it again and again and **flat
regions grow exponentially faster than sharp ones.**

![Left: a sharp basin and a flat basin of equal depth in two dimensions, the flat one enclosing nine times the low-loss area. Right: the ratio of their volumes growing exponentially with the number of parameters](/courses/generalization/volume-of-flat-solutions.svg)

So as $d$ grows, the flat solutions come to dominate the space by volume, and
almost any procedure that lands somewhere low-loss lands in one. The model did
not become more complex; the simple solutions became easier to find.

**Key idea:** on this account, overparametrization is itself a soft
inductive bias. Adding parameters changes the *relative volume* of good and
bad solutions in the helpful direction. That is why the last row of module 2's table said what it
said, and it is the answer to "how can flexibility and inductive bias both
increase at once".

## This also explains the optimizer results

Two experimental findings look strange until you have the volume argument.
Geiping et al. (2021) found that full-batch gradient descent works nearly as
well as SGD on large residual networks, and Chiang et al. (2022) found that
*randomly sampling* parameter vectors until one has low training loss gives
competitive generalization.

Both are what the volume argument predicts. If good solutions dominate the low-loss set by volume, then
finding a low-loss solution *at all* is most of the work, and guess-and-check
succeeds for the same reason a dart thrown at a dartboard usually lands in the
large region.

The conventional story — SGD's implicit bias steers you to a rare good
subspace — requires good solutions to be rare. The volume argument says they
are typical. These experiments are consistent with the second story but do
not settle it: they show that good solutions are easy to find, not that the
optimizer's own bias plays no part, and both effects may operate at once.

## What this buys you in practice

**Measure it.** For a small model, `np.linalg.eigvalsh` on the Hessian, or on
the Gauss-Newton or Fisher approximation, gives you the spectrum directly. For
a large one, Lanczos methods get the top eigenvalues without ever forming the
matrix (`torch.autograd.functional.hvp` gives Hessian-vector products, which is all Lanczos
needs). The eigenvalue spectrum of a trained network is one of the most
informative diagnostics available and is very rarely looked at.

**It tells you what rank an adapter needs.** LoRA works because weight updates
during fine-tuning are low-rank — the data constrains few directions. The
effective dimension of the update is the principled version of "what rank
should I use", and it explains why rank 8 is so often enough.

**It is the case for weight averaging.** Stochastic weight averaging (SWA) and
model soups average several checkpoints. Averaging points in a flat basin
lands you nearer the centre of it, which is flatter still. That is the whole
mechanism, and it is why these methods cost almost nothing and usually help.

**It reframes "my model is too big".** If a model is underperforming, the
useful question is not "does it have too many parameters" but "are its
solutions sharp". Sharpness-aware minimization (SAM) attacks this directly by
optimizing for low loss in a *neighbourhood* rather than at a point, and it is
the most direct practical use of everything on this page.

**And it kills parameter counting for good.** A model with a hundred times the
parameters can have a *lower* effective dimension, a smaller compressed size,
and a tighter generalization bound. Parameter count tells you about memory and
FLOPs. It does not tell you about complexity, and it frequently points the
wrong way.

## Next

Everything above is a claim about what happens as models grow. The next module
measures it: a linear model where you can watch the test error rise, fall, and
the effective dimension saturate — all in a loop over `d`.
