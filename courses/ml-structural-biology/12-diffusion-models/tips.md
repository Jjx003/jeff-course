# Study guide

## Derive the marginal yourself

Do the two-step substitution in the theory notes on paper and get
$1 - \alpha_t\alpha_{t-1}$ for the combined variance. It takes three lines and it
is the only algebra in diffusion that you actually need to be able to reproduce.
Everything else — the ELBO decomposition, the posterior mean — follows from
Gaussian conjugacy and can be looked up.

Then write the four-line training loop from memory:

```text
x0 ~ data
t  ~ Uniform{1..T}
eps ~ N(0, I)
xt = sqrt(abar[t]) * x0 + sqrt(1 - abar[t]) * eps
loss = || eps - eps_theta(xt, t) ||^2
```

If you can write that and explain why the weighting factor was dropped, you have
the paper.

## Retrieval prompts

- Write $q(\mathbf{x}_t\mid\mathbf{x}_0)$ and explain why it is closed form.
- Why is the reverse conditional approximately Gaussian, and what does that
  require of the schedule?
- What did dropping the ELBO weighting factor trade away, and what did it buy?
- Give the relationship between $\boldsymbol{\epsilon}_\theta$ and the score.
- Write the classifier guidance modification to the score. What must you be
  careful to evaluate the guidance term on?
- Name three things that change when diffusing protein structures rather than
  images.

## Common traps

- **Thinking the reverse process is Gaussian because of an approximation in the
  network.** It is a property of small-step diffusion processes; the network only
  has to estimate the mean.
- **Believing diffusion gives you a usable likelihood.** The trained objective is
  not the ELBO, and Boltzmann reweighting needs something else (module 25).
- **Applying guidance at the noisy sample.** Compute
  $\hat{\mathbf{x}}_0$ first, then guide, and backpropagate through the denoiser.
- **Copying a noise schedule from an image model.** Coordinates have physical
  units; set the schedule against the radius of gyration.
- **Forgetting the centre-of-mass projection.** A silent source of wasted
  capacity.
- **Confusing sampling steps with training steps.** $T = 1000$ in training does
  not mean 1000 steps at inference; DDIM and strong conditioning cut it to tens.

## Formulas to have cold

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$$

$$\mathcal{L}_{\text{simple}} = \mathbb{E}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|^2\right]$$

$$s_\theta(\mathbf{x}_t) = -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)}{\sqrt{1-\bar{\alpha}_t}}, \qquad \hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta}{\sqrt{\bar{\alpha}_t}}$$

$$\nabla\log p(\mathbf{x}\mid\mathbf{y}) = \nabla\log p(\mathbf{x}) + \nabla\log p(\mathbf{y}\mid\mathbf{x})$$

## Productive extension

Implement DDPM on a two-dimensional toy distribution — a spiral or a mixture of
Gaussians — in fifty lines, and then add classifier guidance toward a region of
the plane. Watch what happens as you increase the guidance strength: the samples
first move toward the target region, then leave the data manifold entirely. That
transition is the single most useful intuition for reading any guided-sampling
paper in modules 17 and 20, and you cannot get it from reading.
