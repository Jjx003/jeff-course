## Deriving the closed-form marginal

The one algebraic step worth doing by hand, because everything else follows.
Start from one step,
$\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1-\alpha_t}\,\boldsymbol{\epsilon}_t$
with fresh noise $\boldsymbol{\epsilon}_t \sim \mathcal{N}(0,\mathbf{I})$ at every
step, and compose two of them.

> **Derivation (two steps of noising):** Substituting the step for
> $\mathbf{x}_{t-1}$:
>
> $$\mathbf{x}_t = \sqrt{\alpha_t}\left(\sqrt{\alpha_{t-1}}\mathbf{x}_{t-2} + \sqrt{1-\alpha_{t-1}}\boldsymbol{\epsilon}_{t-1}\right) + \sqrt{1-\alpha_t}\boldsymbol{\epsilon}_t$$
>
> $$= \sqrt{\alpha_t\alpha_{t-1}}\,\mathbf{x}_{t-2} + \underbrace{\sqrt{\alpha_t(1-\alpha_{t-1})}\,\boldsymbol{\epsilon}_{t-1} + \sqrt{1-\alpha_t}\,\boldsymbol{\epsilon}_t}_{\text{sum of independent Gaussians}}$$
>
> Independent zero-mean Gaussians add in variance:
> $\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\alpha_{t-1}$. So the
> two-step noise is a single Gaussian with variance $1 - \alpha_t\alpha_{t-1}$.
> Induction gives
>
> $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \bar{\alpha}_t = \prod_{s=1}^t \alpha_s.$$

Note the coefficients always satisfy $(\sqrt{\bar\alpha_t})^2 + (\sqrt{1-\bar\alpha_t})^2 = 1$
— the process is **variance-preserving**, which keeps activations at a consistent
scale across noise levels and is why the network can share weights across $t$.

## Noise schedules

The schedule determines how information is destroyed over time, and it matters
more than the architecture in many settings.

**Linear** (DDPM original): $\beta_t$ from $10^{-4}$ to $0.02$ over $T = 1000$.
Simple, works, but destroys information too quickly at the end — the last ~20% of
steps carry almost no signal and are nearly wasted (at $t = 800$ the signal
coefficient $\sqrt{\bar\alpha_t}$ is already down to 0.04).

**Cosine** (Nichol & Dhariwal): define
$f(t) = \cos^2\!\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right)$ with a small
offset $s$, then set $\bar{\alpha}_t = f(t)/f(0)$. The normalisation is not
cosmetic: without it $\bar\alpha_0 \ne 1$, so the schedule would start with the
data already slightly noised. The offset $s$ exists to keep $\beta_t$ from
vanishing near $t = 0$; dividing by $f(0)$ is what puts the start back where it
belongs. Information is then destroyed more evenly than under the linear
schedule, which improves likelihood and sample quality.

**Structure-specific schedules.** For molecular coordinates, the noise scale can
be set in absolute Ångströms. A natural design is to make the final noise level
comparable to the radius of gyration of a typical protein — enough to fully
randomise, not so much that most steps are spent on an irrelevantly large cloud.
AlphaFold3 and RFdiffusion both use schedules tuned to physical length scales
rather than borrowed from image models.

A diagnostic worth running on any diffusion model you build: plot the
signal-to-noise ratio $\bar{\alpha}_t/(1-\bar{\alpha}_t)$ on a log scale against
$t$. If it is nearly flat over a long stretch, those steps are doing little work.

## DDIM and deterministic sampling

DDPM sampling is stochastic: each reverse step adds fresh noise. Song, Meng and
Ermon's DDIM defines a family of non-Markovian processes with the same marginals
but adjustable stochasticity, including a fully deterministic member.

Two consequences matter here:

**Speed.** Deterministic sampling tolerates far fewer steps — 20 to 50 instead of
1000 — because there is no injected noise to average out. This is why practical
structure models sample in tens of steps.

**Invertibility.** Deterministic sampling defines an invertible map between noise
and data, so you can encode a real structure into its latent noise, modify, and
decode. That enables interpolation between two real structures and controlled
editing, which is directly useful for conformational analysis and for design
tasks phrased as "keep this, change that".

The deterministic limit also connects to module 13: it is an ODE, the *probability
flow ODE*, which is precisely the object flow matching learns directly.

## Guidance in practice, with the failure mode

Classifier guidance modifies the score:

$$\tilde{s}(\mathbf{x}_t) = s_\theta(\mathbf{x}_t) + \lambda \nabla_{\mathbf{x}_t}\log p(\mathbf{y}\mid\mathbf{x}_t)$$

The subtlety that causes most practical trouble: the guidance term must be
evaluated at the *noisy* $\mathbf{x}_t$, not at clean data. But your restraint —
fit to a density map, a distance constraint, a chemical score — is defined on
clean structures. Evaluating it on a half-noised cloud of atoms is meaningless.

The standard fix, used by CryoBoltz among others, is to compute the guidance on
the model's current estimate of the clean structure:

$$\hat{\mathbf{x}}_0(\mathbf{x}_t) = \frac{\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)}{\sqrt{\bar{\alpha}_t}}, \qquad \text{guide with } \nabla_{\mathbf{x}_t}\log p(\mathbf{y}\mid\hat{\mathbf{x}}_0(\mathbf{x}_t))$$

This requires backpropagating through the denoiser, which is expensive but
tractable, and it is the difference between guidance that works and guidance that
produces artefacts.

The second practical issue is the guidance strength $\lambda$. Too small and the
condition is ignored; too large and samples leave the data manifold, producing
structures that satisfy the restraint while being physically absurd. Schedules
that ramp $\lambda$ over the trajectory — weak early when the structure is
undetermined, strong late when it is nearly formed — are standard, and CryoBoltz's
"multiscale" guidance is exactly this idea applied at two spatial scales.

## Diffusion on $SO(3)$

For frame-based protein diffusion the rotation component needs its own process.

The analogue of a Gaussian on $SO(3)$ is the heat kernel — the distribution of
Brownian motion on the group after time $t$. Because it depends on a rotation
only through its angle $\omega$, it is a class function, and it expands as a sum
over irreducible representations whose terms are the **characters**
$\chi_\ell(\omega) = \sin\!\left((\ell+\tfrac{1}{2})\omega\right)/\sin(\omega/2)$
(the traces of the Wigner-D matrices, not the matrix entries themselves):

$$f_t(\omega) = \sum_{\ell=0}^{\infty}(2\ell+1)\,e^{-\ell(\ell+1)t}\,\frac{\sin\!\left((\ell+\tfrac{1}{2})\omega\right)}{\sin(\omega/2)}$$

That is the density *with respect to Haar measure on the group*. To sample, you
want the density of the angle alone, and pushing forward to $\omega \in [0,\pi]$
brings in the Jacobian of the change of variables:

$$p_t(\omega) = \frac{1-\cos\omega}{\pi}\,f_t(\omega)$$

**Pitfall:** Forgetting that factor. Sampling $\omega$ from $f_t$ alone
oversamples small rotations, because the volume of the set of rotations by a small angle
vanishes like $\omega^2$ and the naive density does not know it. In practice
$p_t(\omega)$ is precomputed on a grid and sampled by inverse transform.

The rest of the machinery carries over: a forward process that pushes rotations
toward the uniform distribution on $SO(3)$, a learned reverse process, and a
score defined with respect to the manifold's tangent space. FrameDiff (Yim et
al.) worked this out for protein backbones; RFdiffusion uses a related scheme
built on RoseTTAFold.

The seminar question worth asking: **is manifold diffusion necessary, or is
Euclidean diffusion on coordinates with augmentation enough?** AlphaFold3 is
evidence for the latter at scale, RFdiffusion for the former at smaller scale.
The honest answer today is that both work and the manifold version is more sample
efficient — which is exactly the pattern from module 7.

## Common implementation errors

Worth knowing because they produce plausible-looking but wrong results:

1. **Forgetting to remove the centre of mass** when diffusing coordinates. The
   model then wastes capacity on absolute position and samples drift.
2. **Using an image-derived noise schedule** for coordinates measured in
   Ångströms. The scales are unrelated and the SNR curve ends up badly shaped.
3. **Applying guidance at $\mathbf{x}_t$ instead of $\hat{\mathbf{x}}_0$.**
   Produces artefacts that look like the model failing.
4. **Evaluating sample diversity without checking validity.** A model that
   generates diverse chemically invalid structures scores well on diversity
   metrics.
5. **Reporting the ELBO for a model trained with $\mathcal{L}_{\text{simple}}$**
   as if it were the optimised objective. It is not the objective the model was
   trained on.
