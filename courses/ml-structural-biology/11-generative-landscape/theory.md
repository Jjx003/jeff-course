## The ELBO, derived

Worth doing once, because the same decomposition explains why the KL term appears
and what the "gap" is. Start from the log marginal likelihood
$\log p_\theta(\mathbf{x})$, which you cannot compute, and try to bound it using
an encoder $q_\phi(\mathbf{z}\mid\mathbf{x})$ you choose.

> **Derivation (the ELBO and its gap):** Multiply and divide by $q_\phi$ inside
> the integral:
>
> $$\log p_\theta(\mathbf{x}) = \log \int p_\theta(\mathbf{x}, \mathbf{z})\,d\mathbf{z} = \log \mathbb{E}_{q_\phi}\!\left[\frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right]$$
>
> $\log$ is concave, so by Jensen's inequality the log of an average is at least
> the average of the log:
>
> $$\log p_\theta(\mathbf{x}) \ge \mathbb{E}_{q_\phi}\!\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right] = \mathcal{L}_{\text{ELBO}}$$
>
> Expanding $p_\theta(\mathbf{x},\mathbf{z}) = p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})$ splits this into
> $\mathbb{E}_{q_\phi}[\log p_\theta(\mathbf{x}\mid\mathbf{z})] - D_{\mathrm{KL}}(q_\phi\,\|\,p)$,
> the reconstruction-minus-KL form. For the gap, write instead
> $p_\theta(\mathbf{x},\mathbf{z}) = p_\theta(\mathbf{z}\mid\mathbf{x})\,p_\theta(\mathbf{x})$:
> the ELBO becomes $\log p_\theta(\mathbf{x}) - \mathbb{E}_{q_\phi}[\log(q_\phi/p_\theta(\mathbf{z}\mid\mathbf{x}))]$, so
>
> $$\log p_\theta(\mathbf{x}) - \mathcal{L}_{\text{ELBO}} = D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, p_\theta(\mathbf{z}\mid\mathbf{x})\right) \ge 0.$$

The bound is tight exactly when the encoder matches the true posterior.

**Why this matters for cryo-EM.** In cryoDRGN the latent $\mathbf{z}$ is the
conformational state of a particle. The encoder is doing amortised inference:
given one noisy image, what conformation is this molecule in? The KL term pulls
the latent distribution toward a standard normal, which is what makes the latent
space continuous and traversable rather than a scattered lookup table. Turn the
KL weight down and you get a better reconstruction with a latent space you cannot
interpolate through; turn it up and you get posterior collapse, where the decoder
ignores $\mathbf{z}$ entirely and produces one average structure. Tuning that
balance is a real practical issue in heterogeneity analysis, not a formality.

## Posterior collapse, and why it is a scientific hazard here

In a normal VAE application, posterior collapse produces a boring model. In
cryo-EM it produces a **wrong scientific conclusion**: "this dataset is
homogeneous" when it is not.

The mechanism: if the decoder is powerful enough to reconstruct the data
reasonably well without using $\mathbf{z}$, the KL term makes it strictly
advantageous to set $q_\phi(\mathbf{z}\mid\mathbf{x}) \approx p(\mathbf{z})$ and
ignore the latent. The model then has zero KL cost and slightly worse
reconstruction, which can be a better ELBO overall.

**Pitfall:** The converse hazard is worse and more common in practice. If the
latent has capacity to spare, it will encode *anything* that varies across
images —
including pose errors, defocus, ice thickness, and particle-picking artefacts.
The result is a beautifully structured latent space whose axes correspond to
nothing biological. Module 19 spends real time on how to tell these apart,
because the failure looks exactly like success.

## Change of variables and why flows are constrained

For an invertible $f: \mathbb{R}^d \to \mathbb{R}^d$ with
$\mathbf{x} = f(\mathbf{z})$,

$$p_X(\mathbf{x}) = p_Z(f^{-1}(\mathbf{x})) \left|\det J_{f^{-1}}(\mathbf{x})\right|$$

The determinant of a $d \times d$ Jacobian costs $O(d^3)$ in general, which is
hopeless for $d$ in the thousands. Flow architectures therefore engineer
structure into the Jacobian:

- **Coupling layers** (RealNVP): split $\mathbf{z} = (\mathbf{z}_A, \mathbf{z}_B)$,
  leave $\mathbf{z}_A$ unchanged, and transform $\mathbf{z}_B$ elementwise with
  parameters computed from $\mathbf{z}_A$. The Jacobian is triangular, so the
  determinant is a product of diagonal entries — $O(d)$.
- **Autoregressive flows**: each output depends only on previous inputs, again
  giving a triangular Jacobian.
- **Continuous normalizing flows**: define the transformation as an ODE
  $\frac{d\mathbf{x}}{dt} = v_\theta(\mathbf{x}, t)$; then the log-density change
  is $\frac{d\log p}{dt} = -\nabla \cdot v_\theta$, a trace rather than a
  determinant, estimable stochastically.

That last one is the bridge to module 13. Flow matching trains a CNF without
ever simulating the ODE during training, which removes the main practical
obstacle while keeping the exact-likelihood property available if you are willing
to integrate at inference.

## Score matching, in one page

The identity that makes diffusion work is worth seeing in its original form.

For an energy-based model, the score is
$s_\theta(\mathbf{x}) = \nabla_\mathbf{x} \log p_\theta(\mathbf{x}) = -\nabla_\mathbf{x} E_\theta(\mathbf{x})$,
with $Z_\theta$ gone because it does not depend on $\mathbf{x}$. So if you can
learn the score, you have learned everything about the distribution except its
normalisation — and for sampling, that is enough, since Langevin dynamics

$$\mathbf{x}_{t+1} = \mathbf{x}_t + \frac{\epsilon}{2}s_\theta(\mathbf{x}_t) + \sqrt{\epsilon}\,\boldsymbol{\eta}_t$$

only needs the score.

The obstacle is that you cannot regress on the true score, because you do not
have it. Hyvärinen's score matching converts the intractable objective into one
involving the trace of the Hessian; **denoising score matching** (Vincent 2011)
is the version that scales: perturb the data with Gaussian noise of known scale
and regress the score of the *perturbed* distribution, whose target is available
in closed form as the scaled noise vector.

That is exactly the DDPM training objective, arrived at from a different
direction. Module 12 shows both derivations converging on the same loss, which is
the strongest evidence that the objective is the natural one and not an
engineering accident.

## Choosing a family: a decision procedure

For a structural-biology problem, in rough priority order:

1. **Do you need calibrated probabilities or reweighting?** If yes, you need
   exact likelihood: a flow or an ODE-based model. This is the Boltzmann
   generator case and it dominates everything else.
2. **Is the object a sequence with a natural ordering?** If yes, autoregressive
   is simplest and gives exact likelihood for free.
3. **Do you need an interpretable latent space more than sample quality?** If
   yes, a VAE. This is the cryo-EM heterogeneity case.
4. **Do you need to condition at inference on something not seen during
   training?** If yes, diffusion or flow matching, because guidance is available.
5. **Otherwise**, diffusion or flow matching, because training is stable and
   sample quality is high.

Notice that (1) and (3) are the only cases where diffusion is not the default,
and both appear in this track. That is a fair summary of why the field looks the
way it does.
