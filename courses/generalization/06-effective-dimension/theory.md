# The spectrum, and where else it shows up

## $\alpha$ is not arbitrary

The definition needs a scale $\alpha$ to decide what counts as a large
eigenvalue. Where does it come from?

In the Bayesian reading it is not a free parameter at all. Take a Gaussian
prior with precision $\alpha$ — that is, $\operatorname{Var}(w_i) = 1/\alpha$
— and a Gaussian likelihood. The posterior precision is
$A = \alpha I + H$ where $H$ is the likelihood's curvature. The fraction of
direction $i$'s posterior determined by the data rather than the prior is
exactly

$$\frac{\lambda_i}{\lambda_i + \alpha}$$

So $N_{\text{eff}}$ is literally **the number of parameters the data
determined rather than the prior**, and $\alpha$ is the prior precision. In
ridge regression $\alpha$ is your regularization coefficient, and this
quantity has been known there for decades as the **effective degrees of
freedom**.

That is a useful piece of orientation: this is not a deep-learning invention.
It is a standard statistical quantity that the deep learning literature
rediscovered under a new name.

## Relatives you will meet

The same picture appears under several names, and recognizing them saves time.

| Name | What it counts | Where you meet it |
|---|---|---|
| Effective degrees of freedom | $\sum \lambda_i/(\lambda_i+\alpha)$ | ridge regression, smoothing splines |
| Effective rank | tail mass over the next eigenvalue, $r_k = \sum_{i>k}\lambda_i / \lambda_{k+1}$ | Bartlett et al. (2020) on benign overfitting |
| Participation ratio | $(\sum\lambda_i)^2/\sum\lambda_i^2$ | physics, neuroscience |
| Explained variance / PCA | top-$k$ eigenvalue mass | everywhere |
| Sloppy models | few stiff directions, many sloppy | systems biology |
| Intrinsic dimension | dimensions needed for a given loss | Li et al. (2018), the LoRA motivation |

They differ in how they soften the threshold and in which matrix they apply
to. They are all answering "how many directions matter".

**Key idea:** the recurring empirical finding across all of these fields is
that real high-dimensional models have **spectra that decay fast**. A handful
of stiff directions, a long tail of sloppy ones. That shape is why
overparametrized models are not as complex as their parameter counts suggest,
and it is not specific to neural networks — it turns up in models of cell
signalling and in fits to particle physics data.

## Which matrix?

"The Hessian" is ambiguous for a neural network, and the choices matter.

**The true Hessian** $\nabla^2 \mathcal{L}$ is indefinite — it has negative
eigenvalues, even at the end of training, because the landscape is
non-convex. $\lambda/(\lambda+\alpha)$ misbehaves for negative $\lambda$, so
people usually take absolute values or drop them.

**The Gauss-Newton matrix** $J^\top H_{\text{out}} J$, where $J$ is the
Jacobian of outputs with respect to parameters, is positive semi-definite by
construction and is the Hessian's dominant part near a minimum. Usually the
right choice.

**The Fisher information matrix** coincides with Gauss-Newton for the losses
we use (squared error, cross-entropy) and has a cleaner statistical meaning:
how much the data tells you about each direction. It is what appears in
natural gradient methods and in the Laplace approximation.

**The empirical Fisher**, $\frac{1}{n}\sum_i g_i g_i^\top$ built from
per-example gradients, is the cheap approximation everyone actually uses. Be
aware it is *not* the Fisher and can differ substantially near a minimum,
where the gradients it averages are all near zero.

For the linear model in the next module none of this arises: the Hessian of
squared error is exactly $X^\top X$, constant everywhere.

## Computing it at scale

Forming a $d \times d$ Hessian is impossible past a few thousand parameters.
You do not need to.

**Hessian-vector products** cost about one extra backward pass:
$Hv = \nabla(\nabla\mathcal{L} \cdot v)$. In PyTorch,
`torch.autograd.functional.hvp(f, params, v)` computes exactly that double
backward pass. `torch.func` has no `hvp` of its own; there the idiom is
`torch.func.jvp(torch.func.grad(f), (params,), (v,))`, forward-mode
differentiation of the gradient, which is usually faster.

**Lanczos** builds an estimate of the extreme eigenvalues from a sequence of
such products — typically 50 to 100 of them for a usable picture of the top
of the spectrum. `scipy.sparse.linalg.eigsh` accepts a `LinearOperator`, so
you can pass the product function without ever forming the matrix.

**Stochastic trace estimation (Hutchinson)** gives $\operatorname{tr}(f(H))$
for a function $f$ from random probes, which is enough for
$N_{\text{eff}}$ since it is a trace: $N_{\text{eff}} =
\operatorname{tr}\!\left(H(H+\alpha I)^{-1}\right)$.

A few hundred Hessian-vector products gives a usable spectrum for a model
with millions of parameters. This is very affordable and almost nobody does
it.

## The counterexample, properly

Dinh et al. (2017) is worth stating precisely because it is frequently
misquoted in both directions.

For a ReLU network, the map $(W_1, W_2) \mapsto (cW_1, W_2/c)$ leaves the
function unchanged, because ReLU is positively homogeneous:
$\text{ReLU}(cz) = c\,\text{ReLU}(z)$ for $c>0$. But it does not leave the
Hessian unchanged — curvature is redistributed between the layers, and by
taking $c$ large you can make the eigenvalues arbitrarily large.

So: **two parameter vectors computing the identical function, with
arbitrarily different sharpness.** Sharpness cannot be a function of the
learned function alone, so no theorem of the form "flatter implies better
generalization" can be true as stated.

What survives:

- Among solutions found by the *same* procedure with the *same*
  parametrization, flatter ones generalize better. This is the empirical
  regularity, and it is not spurious.
- Reparametrization-invariant notions of flatness exist — for example
  measuring curvature relative to the parameter scale, or using the
  Fisher-Rao norm — and behave better.
- The information-theoretic version has no such problem. Compressibility of
  the *description* is invariant up to the invariance theorem's constant, and
  that is the quantity module 4's bound actually uses. Flatness is a proxy;
  description length is the thing.

That last point is a good note to end on. Where flatness and compressibility
disagree, trust compressibility — it is the one with the theorem attached.
