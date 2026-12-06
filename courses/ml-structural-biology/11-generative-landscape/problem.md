# Choosing a generative model

Everything from module 12 onward is generative. Protein design generates
sequences and structures; cryo-EM reconstruction generates a distribution over
conformations; ensemble methods generate Boltzmann-weighted samples; cofolding
models generate coordinates. Before meeting diffusion in detail, it is worth
laying out the alternatives and understanding what each one trades away — because
the choices made in this field only make sense against that background.

A generative model is an attempt to represent a distribution $p(\mathbf{x})$ from
samples. The families differ in which of three operations they make easy.

| | Sample from $p$ | Evaluate $p(\mathbf{x})$ | Condition on $\mathbf{y}$ |
|---|---|---|---|
| Autoregressive | Sequential, slow for long $\mathbf{x}$ | Exact | Natural via prefix |
| Normalizing flow | Fast, one pass | Exact | Awkward |
| VAE | Fast, one pass | Lower bound only | Natural via encoder or decoder input |
| GAN | Fast, one pass | None | Via conditional input |
| Energy-based | Slow (MCMC) | Unnormalised only | Natural, add energy terms |
| Diffusion / flow matching | Moderate, many steps | Approximate (ELBO or ODE) | Very natural, including at inference |

![Comparison of generative model families showing how each one gets from noise or latent variables to data, and what it can and cannot compute](/courses/ml-structural-biology/11-generative-landscape.svg)

*The families differ in what path they take from a simple distribution to a
complicated one, and that path determines which questions they can answer.*

## Learning objectives

By the end of this module you should be able to:

- state what each family makes easy and what it makes impossible;
- write the VAE objective and explain each term, including why cryo-EM needs it;
- explain the change-of-variables formula and why it constrains flow
  architectures;
- explain why an energy-based model gives you unnormalised density and why that
  is enough for some purposes and not others;
- say why diffusion won for structural biology specifically.

## Autoregressive models

Factorise by the chain rule:

$$p(\mathbf{x}) = \prod_{i=1}^{n} p(x_i \mid x_{<i})$$

Train by maximum likelihood — the loss is exactly the negative log-likelihood, no
approximation anywhere. This is what protein language models do (module 22), what
genome models do (module 24), and what inverse-folding decoders do (module 15).

Strengths: exact likelihoods, stable training, and a natural way to score any
sequence, which is what makes zero-shot variant effect prediction possible.

Weaknesses for structure: you must impose an ordering, and 3-D coordinates have
no natural one. Generating $L$ residues' worth of geometry one at a time
accumulates error, and early mistakes cannot be revised. For sequences the
ordering is given by the chain; for structures it is arbitrary.

## Variational autoencoders

Introduce a latent variable $\mathbf{z}$ with a simple prior, and a decoder
$p_\theta(\mathbf{x} \mid \mathbf{z})$. The marginal likelihood
$p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})\,d\mathbf{z}$
is intractable, so introduce an encoder $q_\phi(\mathbf{z}\mid\mathbf{x})$ and
maximise the evidence lower bound:

$$\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\left[\log p_\theta(\mathbf{x}\mid\mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, p(\mathbf{z})\right)$$

The first term is reconstruction: can the decoder rebuild the input from the
latent? The second is regularisation: is the encoder's posterior close to the
prior? The gap between the ELBO and the true log-likelihood is the KL divergence
between the approximate and true posterior, which you cannot compute — hence
"lower bound only".

Training uses the **reparameterisation trick**: sample
$\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$
with $\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$, so the randomness is in
$\boldsymbol{\epsilon}$ and gradients flow through $\boldsymbol{\mu}$ and
$\boldsymbol{\sigma}$.

**Key idea:** The single most important application of a VAE in structural
biology is cryoDRGN (module 19), and the reason is that VAEs give you an
*interpretable latent space*. In cryo-EM you do not primarily want to
generate new particles — you want to discover that your dataset contains a
continuum of conformations and see how they are organised. A latent variable per
particle, laid out in a low-dimensional space you can cluster and traverse, is
exactly the right object. Sample quality, where VAEs are weak relative to
diffusion, is not what is being asked for.

The characteristic VAE failure is **blurriness**: a Gaussian likelihood plus an
averaging posterior produces outputs that are means over plausible answers. For
cryo-EM this is tolerable because the target — a density map — is already a
smooth field. For sharp structure generation it is not, which is one reason
design methods moved to diffusion.

## Normalizing flows

Build an invertible map $f_\theta$ from a simple base distribution to the data,
and use change of variables:

$$\log p(\mathbf{x}) = \log p_0(f_\theta^{-1}(\mathbf{x})) + \log\left|\det \frac{\partial f_\theta^{-1}}{\partial \mathbf{x}}\right|$$

Exact likelihood *and* fast sampling — the best of both. The price is severe:
every layer must be invertible with a tractable Jacobian determinant. That rules
out most useful architectures and forces designs like coupling layers, which
split coordinates and transform half conditioned on the other half.

**Key idea:** Flows are central to this track for one reason: **Boltzmann
generators** (module 25) need exact likelihoods. If you want to sample structures and reweight
them to the Boltzmann distribution, you must know the probability with which you
generated each sample, and a flow hands it to you in the same pass that produced
the sample.

The honest comparison is a cost comparison rather than a possibility one. Any
continuous-time model with an ODE formulation can give you the density —
including a diffusion model, read as its probability-flow ODE — by integrating
$\nabla\cdot v$ along the trajectory. But that is a full trajectory plus a
divergence estimate per sample, and it inherits the integrator's discretisation
error, which is precisely the wrong property when the number you want is an
importance weight. Flows pay the cost once, at design time, in architectural
constraints. This is the clearest case in the field where an architectural
constraint is accepted because a downstream requirement demands it.

## Energy-based models

Define an unnormalised density through an energy function:

$$p_\theta(\mathbf{x}) = \frac{e^{-E_\theta(\mathbf{x})}}{Z_\theta}, \qquad Z_\theta = \int e^{-E_\theta(\mathbf{x})}\,d\mathbf{x}$$

Maximally flexible — $E_\theta$ can be any network. The partition function
$Z_\theta$ is intractable, so training requires MCMC sampling from the model
(contrastive divergence and relatives), which is slow and unstable, and sampling
at inference requires MCMC too.

Why they still matter conceptually:

- **Physics is an energy-based model.** The Boltzmann distribution
  $p(\mathbf{x}) \propto e^{-U(\mathbf{x})/k_BT}$ is exactly this form, with a
  known energy function. Module 25 is essentially about the relationship between
  learned EBMs and this known one.
- **Energies compose.** Add two energy terms and you get the product of
  distributions. Combining a learned structural prior with an experimental
  restraint is trivially expressible as $E_{\text{total}} = E_{\text{prior}} +
  \lambda E_{\text{data}}$, which is precisely what guided reconstruction
  (module 20) does.
- **The score is what survives.** $\nabla_\mathbf{x} \log p(\mathbf{x}) =
  -\nabla_\mathbf{x} E_\theta(\mathbf{x})$ does not involve $Z$. Score-based
  diffusion is, from one angle, the trick of learning the gradient of the energy
  and never touching the normalisation. Module 12 develops this.

## GANs

A generator and a discriminator in a minimax game. Sharp samples, fast sampling,
no likelihood at all, and notoriously unstable training with mode collapse.

They had a brief moment in this field around 2018–2020 and essentially vanished
after diffusion arrived. The reason is diagnostic: **no likelihood means no
principled way to evaluate coverage.** In protein design you care intensely
about whether you can generate the full diversity of plausible solutions, not
just one convincing one, and a GAN cannot tell you. Mode collapse in image
generation is a quality problem; in design it is a scientific failure.

## Diffusion and flow matching

Both learn a *path* from noise to data, and train by regression on a target that
is available in closed form given a data point.

This is the property that made them win, and it is worth stating precisely.

**Key idea:** The training objective is a simple supervised regression — no
adversarial game, no MCMC, no invertibility constraint, no posterior
approximation. Everything hard has been moved into the *sampling* procedure,
which takes many steps but is otherwise straightforward.

For structural biology specifically, four properties matter:

1. **Conditioning is easy, including at inference time.** You can steer sampling
   with a signal the model was never trained on, by adding a term to the update.
   This is what enables CryoBoltz's density guidance (module 20) and motif
   scaffolding with a partially fixed structure (module 17).
2. **The data need not be Euclidean.** The framework extends to manifolds —
   rotations, frames, torsion angles — which is what SE(3) diffusion for protein
   backbones requires.
3. **Sample diversity is controllable.** Temperature-like knobs on the noise
   schedule trade diversity against quality, which is directly useful when you
   want many distinct design candidates.
4. **The model composes with strong conditioning.** With a rich conditioning
   signal — an AlphaFold-style trunk — far fewer denoising steps are needed,
   which is why AlphaFold3's decoder runs 200 of them rather than the thousands
   an unconditional image model needs.

## Recap

- The families differ in whether they give you fast sampling, exact likelihood,
  and easy conditioning; no family gives all three without a cost.
- Autoregressive models give exact likelihoods and are the right choice for
  sequences, where an ordering exists.
- VAEs give an interpretable latent space, which is what cryo-EM heterogeneity
  analysis needs, at the cost of blurry samples and a likelihood bound.
- Flows give exact likelihoods at the cost of architectural constraints, which is
  the price Boltzmann generators pay to enable reweighting.
- Energy-based models are the closest to physics, compose additively, and are
  hard to train — but the score survives, and score-based diffusion is the
  practical descendant.
- Diffusion and flow matching moved the difficulty from training to sampling, and
  their easy inference-time conditioning is why they took over structural
  biology.

Next: diffusion in full detail.
