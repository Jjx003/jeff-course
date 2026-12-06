# Diffusion

Ho, Jain and Abbeel's *Denoising Diffusion Probabilistic Models* (NeurIPS 2020)
is the paper that made diffusion practical, and it underlies AlphaFold3,
RFdiffusion, Chroma, and every guided-sampling method in the later modules. It is
also a paper whose derivation looks intimidating and whose conclusion is
remarkably simple: **train a network to predict the noise that was added to a
data point**.

This module builds that result from both directions — the variational one and the
score-based one — and then covers what changes when the data are protein
structures rather than images.

## Learning objectives

By the end of this module you should be able to:

- write the forward process and its closed-form marginal at arbitrary $t$;
- explain why the reverse process can be modelled as Gaussian;
- derive the simplified training objective and say what was discarded;
- state the equivalence between noise prediction, score estimation, and clean-data
  prediction;
- explain classifier and classifier-free guidance and why guidance is the reason
  diffusion suits this field;
- describe what changes for SE(3)-valued data.

## The forward process

Take a data point $\mathbf{x}_0$ and destroy it gradually with Gaussian noise
over $T$ steps:

$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\ \beta_t \mathbf{I}\right)$$

with a variance schedule $\beta_1 < \beta_2 < \cdots < \beta_T$, small and
increasing. There are no learned parameters here — the forward process is fixed.

![Diagram of the diffusion forward process adding noise step by step and the learned reverse process denoising back to data](/courses/ml-structural-biology/12-diffusion-process.svg)

*Forward: fixed, closed-form, no parameters. Reverse: learned, one small
Gaussian step at a time. The whole method rests on the fact that for small steps
the true reverse conditional is itself approximately Gaussian.*

The essential algebraic fact is that you can jump to any $t$ in one step. Define
$\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$. Then

$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\ (1-\bar{\alpha}_t)\mathbf{I}\right)$$

or equivalently

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon}\sim\mathcal{N}(0,\mathbf{I})$$

Why should $t$ rounds of noising collapse to a single Gaussian with exactly
these coefficients? Try the induction before opening the box.

> **Derivation (the closed-form marginal):** Suppose the claim holds at $t-1$,
> so $\mathbf{x}_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_{t-1}}\,\boldsymbol{\epsilon}'$.
> One more step gives
> $\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1-\alpha_t}\,\boldsymbol{\epsilon}_t$, so
>
> $$\mathbf{x}_t = \sqrt{\alpha_t\bar\alpha_{t-1}}\,\mathbf{x}_0 + \underbrace{\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\boldsymbol{\epsilon}' + \sqrt{1-\alpha_t}\,\boldsymbol{\epsilon}_t}_{\text{independent zero-mean Gaussians}}.$$
>
> The mean coefficient is $\sqrt{\bar\alpha_t}$ by definition. Independent
> Gaussians add in variance: $\alpha_t(1-\bar\alpha_{t-1}) + 1 - \alpha_t = 1 - \bar\alpha_t$.
> So $\mathbf{x}_t \sim \mathcal{N}(\sqrt{\bar\alpha_t}\,\mathbf{x}_0,\,(1-\bar\alpha_t)\mathbf{I})$,
> and the base case $t = 1$ is the one-step definition. The theory notes do the
> two-step case explicitly.

This is what makes training cheap: to get a training example at noise level $t$,
sample $t$ uniformly, sample one $\boldsymbol{\epsilon}$, and compute
$\mathbf{x}_t$ directly. No simulation of the chain.

The schedule is designed so $\bar{\alpha}_T \approx 0$, meaning
$\mathbf{x}_T \approx \mathcal{N}(0, \mathbf{I})$ — all information destroyed.
That is the distribution you start from at sampling time.

![Two plots of the original DDPM schedule: the signal and noise coefficients against timestep, crossing each other at around step 260; and the signal-to-noise ratio on a logarithmic axis, passing through 1 at that same step — the two panels showing one event twice — and falling on to about four times ten to the minus five by step 1000](/courses/ml-structural-biology/12-ddpm-schedule.svg)

*The linear β schedule from the original DDPM paper, β from 1e-4 to 0.02 over
1000 steps. Roughly three quarters of the trajectory is spent below SNR 1, which
is where the coarse decisions get made — a fact that matters directly in module
20, where CryoBoltz applies global constraints early and local ones late for
exactly this reason. Regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

What that looks like on an actual protein, rather than on a curve:

![Two rows of structures across six timesteps from t equals 200 down to t equals 1: the noisy input coordinates staying a diffuse cloud until late, and the model's prediction of the final structure resolving from a short fragment into a compact mixed alpha-beta fold, several helices packed against a beta sheet](/courses/ml-structural-biology/rfdiffusion-fig1c-denoising-trajectory.png)

*Watson et al. 2023, Figure 1c (CC BY 4.0). The top row is $\mathbf{x}_t$, the
input at each step; the bottom row is $\hat{\mathbf{x}}_0$, the model's current
guess at the endpoint. The guess becomes protein-like long before the input
does — which is the practical basis for self-conditioning, and for truncating
trajectories early.*

## The reverse process

Generation runs the chain backwards:

$$p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t) = \mathcal{N}\!\left(\mathbf{x}_{t-1};\ \boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\ \sigma_t^2 \mathbf{I}\right)$$

Why is a Gaussian the right form? Because for sufficiently small $\beta_t$, the
true reverse conditional $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$ *is* approximately
Gaussian. This is a classical result about diffusion processes, and it is the
load-bearing assumption of the whole method. It is also why $T$ needs to be
large: small steps are what makes the Gaussian approximation good.

The key tractability result: conditioned on $\mathbf{x}_0$, the reverse
conditional is Gaussian *exactly*, with closed-form parameters:

$$q(\mathbf{x}_{t-1}\mid\mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_{t-1};\ \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0),\ \tilde{\beta}_t\mathbf{I}\right)$$

$$\tilde{\boldsymbol{\mu}}_t = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}\mathbf{x}_0 + \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t, \qquad \tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t$$

So the network's job is to approximate $\tilde{\boldsymbol{\mu}}_t$ without
knowing $\mathbf{x}_0$.

## From the ELBO to noise prediction

Diffusion is a hierarchical VAE with a fixed encoder, so the objective is an
ELBO. What is written below is the **negative** ELBO — a variational upper bound
on $-\log p_\theta(\mathbf{x}_0)$, which is what you minimise:

$$\mathbb{E}\left[\underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_T\mid\mathbf{x}_0)\|p(\mathbf{x}_T))}_{L_T,\ \text{no parameters}} + \sum_{t>1}\underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)\|p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t))}_{L_{t-1}} - \underbrace{\log p_\theta(\mathbf{x}_0\mid\mathbf{x}_1)}_{L_0}\right]$$

Each $L_{t-1}$ compares two Gaussians, one known in closed form and one
learned. Work out what that comparison reduces to, given the network outputs a
noise estimate $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ rather than a mean.

> **Derivation (from a KL to noise prediction):** Two Gaussians with the same
> variance $\sigma_t^2\mathbf{I}$ have
> $D_{\mathrm{KL}} = \frac{1}{2\sigma_t^2}\|\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta\|^2$
> (plus a constant when the variances differ slightly). Substitute
> $\mathbf{x}_0 = (\mathbf{x}_t - \sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon})/\sqrt{\bar\alpha_t}$
> into $\tilde{\boldsymbol{\mu}}_t$; the coefficients simplify to
>
> $$\tilde{\boldsymbol{\mu}}_t = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\boldsymbol{\epsilon}\right).$$
>
> The network sees $\mathbf{x}_t$, so give its mean the same form with
> $\boldsymbol{\epsilon}_\theta$ in place of $\boldsymbol{\epsilon}$. The
> $\mathbf{x}_t$ terms cancel in the difference, leaving
> $\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}(\boldsymbol{\epsilon}_\theta - \boldsymbol{\epsilon})$,
> and squaring over $2\sigma_t^2$ gives
>
> $$L_{t-1} = \frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar{\alpha}_t)}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon},\ t\right)\right\|^2.$$

Ho et al.'s decisive empirical finding is that **dropping the weighting factor
improves sample quality**:

$$\boxed{\ \mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}\left[\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right\|^2\right]\ }$$

Sample a data point, sample a timestep, sample noise, add it, ask the network
what noise was added, take the squared error. Four lines of code.

The weighting factor is large for small $t$ (nearly-clean inputs) and small for
large $t$: with $\sigma_t^2 = \beta_t$ and the linear schedule shown below it is
$0.50$ at $t = 1$ and has fallen fiftyfold, to about $0.010$, by $t = 100$,
where it stays. Dropping it therefore up-weights the high-noise steps, where the
model is learning coarse global structure, relative to the low-noise steps where
it is polishing detail. Sample quality improves; the ELBO gets worse.

**Pitfall:** Claiming a diffusion model trained this way gives you a principled
likelihood. Dropping the weights is a deliberate trade of likelihood for sample
quality — the version that works well is not the version that optimises the
bound.

## Three equivalent parameterisations

The network can predict any of three quantities, related deterministically:

| Predict | Relationship |
|---|---|
| Noise $\boldsymbol{\epsilon}_\theta$ | The DDPM default |
| Clean data $\hat{\mathbf{x}}_0$ | $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta)/\sqrt{\bar{\alpha}_t}$ |
| Score $s_\theta = \nabla\log p(\mathbf{x}_t)$ | $s_\theta = -\boldsymbol{\epsilon}_\theta/\sqrt{1-\bar{\alpha}_t}$ |

Where does the score row come from? Differentiate the log of the Gaussian
$q(\mathbf{x}_t\mid\mathbf{x}_0)$ with respect to $\mathbf{x}_t$.

> **Derivation (noise prediction is score estimation):**
> $\log q(\mathbf{x}_t\mid\mathbf{x}_0) = -\frac{\|\mathbf{x}_t - \sqrt{\bar\alpha_t}\mathbf{x}_0\|^2}{2(1-\bar\alpha_t)} + \text{const}$,
> so its gradient is $-(\mathbf{x}_t - \sqrt{\bar\alpha_t}\mathbf{x}_0)/(1-\bar\alpha_t) = -\boldsymbol{\epsilon}/\sqrt{1-\bar\alpha_t}$.
> Regressing on $\boldsymbol{\epsilon}$ recovers its conditional mean given
> $\mathbf{x}_t$, and averaging the conditional score over the unknown
> $\mathbf{x}_0$ gives the marginal score (denoising score matching, Vincent
> 2011). Hence $s_\theta = -\boldsymbol{\epsilon}_\theta/\sqrt{1-\bar\alpha_t}$.

The score relationship is the bridge to module 11's energy-based view: predicting
noise *is* estimating the gradient of the log-density of the noised data. Song
and Ermon arrived at the same algorithm from score matching and Langevin
dynamics, and Song et al.'s SDE formulation later unified both as discretisations
of a stochastic differential equation.

The choice among the three is not purely cosmetic in practice. $\hat{\mathbf{x}}_0$
prediction behaves better at high noise, where the noise-prediction target is
almost the whole input; $\boldsymbol{\epsilon}$ prediction behaves better at low
noise. Several structure models use $\hat{\mathbf{x}}_0$ prediction for exactly
this reason, since a predicted clean structure can also be checked for chemical
validity mid-trajectory.

## Guidance: why diffusion suits this field

Suppose you want to sample from $p(\mathbf{x}\mid \mathbf{y})$ but trained an
unconditional model. Bayes gives

$$\nabla_\mathbf{x}\log p(\mathbf{x}\mid\mathbf{y}) = \nabla_\mathbf{x}\log p(\mathbf{x}) + \nabla_\mathbf{x}\log p(\mathbf{y}\mid\mathbf{x})$$

The first term is what the diffusion model already learned. The second is the
gradient of a likelihood of your condition given the structure — which you can
often *compute*, without any training at all.

This is **classifier guidance**, and its importance here is hard to overstate:

- If $\mathbf{y}$ is a cryo-EM density map and $\log p(\mathbf{y}\mid\mathbf{x})$
  is a fit-to-density score, you get density-guided structure prediction —
  CryoBoltz (module 20).
- If $\mathbf{y}$ is "the ligand must sit in this pocket", you add a distance
  restraint term.
- If $\mathbf{y}$ is a symmetry requirement, a specified radius of gyration, or a
  fixed motif, you add the corresponding term — Chroma's conditioners
  (module 17).

**Key idea:** A generative model you can steer at inference with an arbitrary
differentiable objective is a fundamentally different tool from one that must be
retrained per condition. Recall module 11: an energy-based view makes conditions additive, and
diffusion inherits that through the score.

**Classifier-free guidance** is the trained-in variant: train one network with
and without the conditioning signal (dropping it randomly), then at sampling time
extrapolate,

$$\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing) + w\left(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \mathbf{y}) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing)\right)$$

with $w > 1$ sharpening adherence to the condition at the cost of diversity.

## What changes for protein structures

Proteins are not images, and three adaptations recur.

**The data live on a manifold.** If you represent residues as SE(3) frames, the
rotation component lives on $SO(3)$, where "add Gaussian noise" is not defined.
The fix is a diffusion process intrinsic to the manifold — Brownian motion on
$SO(3)$, whose transition kernel is the isotropic Gaussian on $SO(3)$ expressible
as a sum over Wigner-D functions. FrameDiff and RFdiffusion do this; translations
diffuse in $\mathbb{R}^3$ as usual.

**Translation invariance must be handled explicitly.** A protein's centre of mass
is arbitrary. Naively diffusing coordinates in $\mathbb{R}^{3N}$ makes the model
learn a distribution over absolute positions, which is meaningless. The standard
fix is to work in the zero-centre-of-mass subspace, projecting out the
translational component at every step.

**Physical validity is not automatic.** A denoiser can output overlapping atoms
or wrong chirality. Options are to represent structures so violations are
impossible (frames, torsions), to add auxiliary losses, or to filter afterwards.
AlphaFold3 chose the last two; RFdiffusion chose the first. The choice is not
permanent: the Baker lab's RFdiffusion3 (preprint September 2025, code and
weights released December 2025) treats individual atoms as the units being
designed, so it can build proteins around ligands and nucleic acids — the same
move to all-atom generation AlphaFold3 made for prediction.

**Fewer steps than images.** Structure generation is usually strongly
conditioned — on a sequence, a trunk representation, a motif — and strong
conditioning means the target distribution is nearly concentrated. Tens to a
couple of hundred steps suffice where an unconditional image model uses
thousands. Quote the actual number when you can: RFdiffusion trains on a
200-step chain and its trajectories are routinely truncated well below that,
while AlphaFold3's inference schedule uses a full 200. "Tens of steps" as a
blanket claim about the field is too tidy.

## Recap

- The forward process is fixed Gaussian noising with a closed-form marginal
  $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$.
- The reverse process is Gaussian because the steps are small; conditioned on
  $\mathbf{x}_0$ it is Gaussian exactly, with closed-form mean.
- The ELBO reduces to a weighted noise-prediction regression, and dropping the
  weights improves samples while worsening the bound.
- Noise prediction, clean-data prediction and score estimation are equivalent
  reparameterisations; the score view connects diffusion to energy-based models.
- Guidance lets you condition at inference on any differentiable objective, which
  is why this framework took over a field full of experimental restraints and
  design constraints.
- For proteins: diffuse on the manifold, remove the translational mode, and
  handle chemical validity explicitly.

Next: flow matching, which arrives at a similar place with a simpler derivation,
and what it enables for conformational ensembles.
