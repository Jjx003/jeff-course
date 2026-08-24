# Study guide

## Put the two training loops side by side

Write the DDPM loop and the flow-matching loop next to each other. They are four
lines each and differ in two places: how $\mathbf{x}_t$ is formed, and what the
regression target is. Being able to produce both from memory, and to say which
generalises which, is the whole technical content of modules 12 and 13.

## Retrieval prompts

- What makes naive CNF training impractical?
- State the conditional flow matching objective and explain why regressing on a
  conditional target recovers the marginal field.
- Write the optimal-transport path and its velocity target.
- Why do straighter paths need fewer integration steps?
- How does AlphaFlow turn AlphaFold2 into a denoiser, and what exactly did it
  have to add to the architecture to do so?
- What is a harmonic prior and what does it save the model from learning?
- Name four baselines an ensemble-generation paper should report against.

## Common traps

- **Treating diffusion and flow matching as rivals.** Diffusion's probability
  flow ODE is a flow with a curved path; flow matching is the more general frame.
- **Reporting diversity as evidence of correctness.** The claim has to be
  distributional.
- **Accepting agreement with MD as ground truth.** MD has its own force-field
  error and convergence problems, and a model trained on MD inherits both.
- **Reading "100x faster than MD" without amortisation.** The MD was already run,
  once, to make the training set.
- **Confusing an ensemble with a trajectory.** Independent samples give
  equilibrium properties only; no rates, no pathways, no mechanism.
- **Forgetting that MSA subsampling is the baseline to beat.** It is a crude
  heuristic, and a principled method that only matches it has not made the case.

## Formulas to have cold

$$\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1, \qquad u_t = \mathbf{x}_1 - \mathbf{x}_0$$

$$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t,\mathbf{x}_1,\mathbf{x}}\left\|v_\theta(\mathbf{x},t) - u_t(\mathbf{x}\mid\mathbf{x}_1)\right\|^2$$

$$u_t(\mathbf{x}) = \mathbb{E}_{p(\mathbf{x}_1\mid\mathbf{x}_t=\mathbf{x})}\left[u_t(\mathbf{x}\mid\mathbf{x}_1)\right]$$

## Productive extension

Pick a protein with two well-characterised conformational states — a transporter
in inward- and outward-facing forms, or a kinase in active and inactive
conformations. Generate an ensemble with an available flow- or diffusion-based
method, and separately generate one by MSA subsampling. Then ask three questions:
does each method recover both states, what relative populations does each imply,
and is there any way to check those populations against experiment? The third
question is the one that has no good answer yet, and finding out for yourself
that it has no good answer is the point of the exercise.
