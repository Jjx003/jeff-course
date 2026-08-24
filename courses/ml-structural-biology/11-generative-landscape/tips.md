# Study guide

## Fill in the table from memory

Six families, three columns: fast sampling, exact likelihood, easy conditioning.
Fill it in blank, then check. The entries you get wrong are the ones to think
about, because each cell corresponds to a real design decision somewhere in this
track.

Then, for each row, name the application in this course that uses it:
autoregressive → protein language models and inverse folding; VAE → cryoDRGN;
flow → Boltzmann generators; EBM → the Boltzmann distribution itself and additive
guidance; diffusion → AlphaFold3, RFdiffusion, Chroma; flow matching → AlphaFlow.

## Retrieval prompts

- Write the ELBO and say what the gap to the true log-likelihood is.
- What is the reparameterisation trick and what problem does it solve?
- Why does a flow layer need a tractable Jacobian determinant, and name two
  architectural answers.
- Why does an energy-based model's score not involve the partition function?
- Give two reasons GANs disappeared from this field.
- Name two properties of diffusion that matter specifically for structural
  biology and not for image generation.

## Common traps

- **Assuming diffusion is always the answer.** Its training objective is a bound,
  not a likelihood, so it cannot do Boltzmann reweighting *as trained*. The
  likelihood is recoverable — integrate the probability-flow ODE and its
  divergence — but that costs a full trajectory per sample and carries
  discretisation error, which is why flows remain the choice when exact
  reweighting is the point.
- **Treating the ELBO as the log-likelihood.** It is a bound with an unknown gap;
  ELBO comparisons across models with different encoders are not comparisons of
  likelihood.
- **Reading a structured VAE latent space as biological.** The latent will encode
  whatever varies, including experimental nuisance factors. This is the central
  hazard of module 19.
- **Thinking posterior collapse is only a training annoyance.** In heterogeneity
  analysis it produces the false conclusion that a dataset is homogeneous.
- **Confusing sample diversity with distributional correctness.** A model can
  produce many different structures without their frequencies meaning anything.

## Formulas to have cold

$$\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q}\left[\log p_\theta(\mathbf{x}\mid\mathbf{z})\right] - D_{\mathrm{KL}}(q_\phi \| p)$$

$$\log p_X(\mathbf{x}) = \log p_Z(f^{-1}(\mathbf{x})) + \log\left|\det J_{f^{-1}}\right|$$

$$p_\theta(\mathbf{x}) = e^{-E_\theta(\mathbf{x})}/Z_\theta, \qquad \nabla_\mathbf{x}\log p_\theta = -\nabla_\mathbf{x} E_\theta$$

## Productive extension

Take one design goal — "generate a 100-residue backbone that scaffolds this
three-residue motif" — and write down, in two sentences each, how you would
attack it with an autoregressive model, a VAE, a flow, and a diffusion model.
The exercise makes the conditioning advantage of diffusion concrete: for three of
the four you have to retrain, and for one you can add a term at sampling time.
That asymmetry is the whole story of module 17.
