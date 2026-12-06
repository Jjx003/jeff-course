## Why the conditional objective works

The theorem deserves a sketch, because it is the same argument that justifies
DDPM's loss and appears again in every "regress on a noisy target" method.

The marginal probability path is a mixture over data points:

$$p_t(\mathbf{x}) = \int p_t(\mathbf{x}\mid\mathbf{x}_1)\,p_{\text{data}}(\mathbf{x}_1)\,d\mathbf{x}_1$$

The vector field that generates this marginal path turns out to be the
conditional field averaged under the posterior over which data point we came
from:

$$u_t(\mathbf{x}) = \mathbb{E}_{p(\mathbf{x}_1\mid\mathbf{x}_t = \mathbf{x})}\left[u_t(\mathbf{x}\mid\mathbf{x}_1)\right]$$

Now show the two objectives have the same gradients. Expand both squares and
compare them term by term.

> **Derivation (CFM and FM share gradients):** Write $v = v_\theta(\mathbf{x}, t)$,
> $u = u_t(\mathbf{x})$ and $u_c = u_t(\mathbf{x}\mid\mathbf{x}_1)$, with
> $(\mathbf{x}, \mathbf{x}_1)$ drawn jointly. Then
>
> $$\mathcal{L}_{\text{FM}} = \mathbb{E}\|v\|^2 - 2\,\mathbb{E}\langle v, u\rangle + \mathbb{E}\|u\|^2, \qquad \mathcal{L}_{\text{CFM}} = \mathbb{E}\|v\|^2 - 2\,\mathbb{E}\langle v, u_c\rangle + \mathbb{E}\|u_c\|^2.$$
>
> The first terms are identical. For the cross terms, $v$ depends only on
> $\mathbf{x}$, so conditioning on $\mathbf{x}$ first (the tower property)
> gives $\mathbb{E}\langle v, u_c\rangle = \mathbb{E}\langle v, \mathbb{E}[u_c\mid\mathbf{x}]\rangle = \mathbb{E}\langle v, u\rangle$,
> using the mixture formula above. The last terms differ, but neither contains
> $\theta$. So
> $\mathcal{L}_{\text{CFM}} = \mathcal{L}_{\text{FM}} + \text{const}$ and the
> gradients match. Equivalently: squared-error regression recovers the
> conditional mean, $v_\theta^*(\mathbf{x}) = \mathbb{E}[u_c\mid\mathbf{x}] = u_t(\mathbf{x})$.

**The same argument in diffusion:** the network regresses on a single noise
sample $\boldsymbol{\epsilon}$, but the minimiser is
$\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t]$, which is what determines the
score. In both cases you regress on a random quantity and get its conditional
expectation, which happens to be the thing you wanted. This is worth internalising
as a general technique rather than a fact about two specific methods.

## Diffusion as a special case

Flow matching with a Gaussian conditional path

$$p_t(\mathbf{x}\mid\mathbf{x}_1) = \mathcal{N}\!\left(\mathbf{x};\ \mu_t(\mathbf{x}_1),\ \sigma_t^2 I\right)$$

recovers different generative models depending on $(\mu_t, \sigma_t)$:

Fix the time convention before reading the table, because the two literatures run
their clocks in opposite directions. Flow matching uses $t = 0$ for the prior and
$t = 1$ for data; DDPM uses $t = 0$ for data and $t = T$ for pure noise. The table
below is written entirely in **flow-matching time**, so the diffusion schedule
appears reversed — $\bar\alpha_{1-t}$, not $\bar\alpha_t$. Mixing the two is the
single most common source of sign and direction errors when porting a schedule
from one framework to the other.

| Path | $\mu_t$ | $\sigma_t$ | Recovers |
|---|---|---|---|
| Variance-preserving | $\sqrt{\bar{\alpha}_{1-t}}\,\mathbf{x}_1$ | $\sqrt{1-\bar{\alpha}_{1-t}}$ | DDPM's probability flow ODE |
| Variance-exploding | $\mathbf{x}_1$ | decreasing in $t$ | Score-based SDE models |
| Optimal transport | $t\,\mathbf{x}_1$ | $1-t$ | Straight-line flow matching |

Check the endpoints in each row: at $t = 1$ every path has $\mu = \mathbf{x}_1$
and $\sigma = 0$, and at $t = 0$ every path is the prior. That check is worth
running whenever you meet a probability path in a paper — it catches a reversed
convention immediately.

So flow matching is a generalisation, and the practical difference is path
curvature. The variance-preserving path curves; the OT path does not. Curvature
is what forces more integration steps, since a straight trajectory is integrated
exactly by a single Euler step and a curved one is not.

This is also why "rectified flow" methods, which iteratively straighten learned
paths, produce few-step or one-step generators.

## The harmonic prior

Sampling $\mathbf{x}_0 \sim \mathcal{N}(0, I)$ independently per atom gives a
cloud with no chain connectivity, so the model must spend early steps discovering
that residues are bonded — capacity spent re-deriving something known.

A **harmonic prior** places a Gaussian on the *differences* between consecutive
residues:

$$p_0(\mathbf{x}) \propto \exp\left(-\frac{\alpha}{2}\sum_{i=1}^{L-1}\|\mathbf{x}_{i+1} - \mathbf{x}_i\|^2\right)$$

This is a Gaussian chain — a random walk with a spring between neighbours, and
exactly the ideal-chain polymer model from polymer physics. Samples look like
unfolded proteins: connected, roughly the right size, no long-range structure.

Sampling from it is straightforward because it is still Gaussian; the covariance
is the inverse of a tridiagonal (graph Laplacian) matrix, and you can sample by
eigendecomposition or by direct simulation of the chain.

**Key idea:** Put known structure in the prior rather than making the model
learn it.

Chroma (module 17) takes this further with a prior that also
encodes realistic radius-of-gyration scaling and chain non-crossing, so its
samples start out looking like plausible globular polymers.

## Reading ensemble evaluation numbers

The metrics that appear in this literature, and what each can hide.

**Per-residue RMSF** (root-mean-square fluctuation) — the standard deviation of a
residue's position across the ensemble, after alignment. Compare predicted RMSF
against MD RMSF, usually by Pearson correlation across residues. A high
correlation means the model knows *which* regions are flexible. It says nothing
about whether the amplitude is right, and nothing about whether the motions are
correlated.

**Ensemble RMSD spread** — the distribution of pairwise RMSDs within the
ensemble. Easy to match by tuning a temperature parameter, so matching it is weak
evidence.

**Recovery of distinct states** — for a protein with known alternative
conformations, does the ensemble contain both? This is the most convincing
qualitative test and the least quantitative one, since it is usually reported for
hand-picked systems.

**Observable agreement** — compute a measurable quantity (an NMR order
parameter, a chemical shift, a SAXS profile) from the predicted ensemble and
compare against experiment. This is the strongest test because it is independent
of both MD and the PDB, and it is used far less often than it should be.

**Free energy differences between states** — the quantity that would actually
settle it, and the one that requires correct Boltzmann weights. Almost never
reported for learned ensemble models, because they cannot compute it.

**Key idea:** Rank the evidence by how independent it is of the training
distribution. Agreement with held-out MD from the same force field is weak;
agreement with an experimental observable is strong.

## What "faster than MD" does and does not mean

Ensemble papers report large speedups over molecular dynamics. The comparison
needs care.

MD produces a *trajectory* — a time-ordered sequence with correct dynamics,
from which you can compute rates, pathways, and mechanisms. A generative model
produces *independent samples* with no time ordering. These are different
objects, and the samples are only useful for equilibrium properties.

For equilibrium properties, the speedup claim is fair and large: sampling a
hundred conformations from a network takes minutes where converged MD takes GPU
weeks. But:

- The model was trained on MD, so the MD cost was paid once, in advance, across
  the training set. The right accounting is amortised, and the claim is about
  transfer to new proteins.
- If the training trajectories were unconverged, the model reproduces
  unconverged statistics quickly. Speed does not fix a bias.
- The comparison should be against MD initialised from a predicted structure with
  modern enhanced-sampling methods, not against naive brute-force MD.

Module 25 makes the same argument about BioEmu, at larger scale and with the same
unresolved core.
