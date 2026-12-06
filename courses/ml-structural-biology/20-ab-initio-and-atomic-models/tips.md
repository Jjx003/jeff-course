# Study guide

## Trace the coarse-to-fine pattern

Three places in this section use the same idea: frequency-limited pose search,
CryoBoltz's guidance schedule, and diffusion sampling itself. Write one sentence
for each explaining what is coarse, what is fine, and why doing the coarse part
first is necessary rather than merely efficient.

The answer in every case is that the objective is smooth at coarse scale and
rough at fine scale, so you use the smooth version to get into the right basin.
Recognising that pattern makes several papers in this track predictable rather
than surprising.

## Retrieval prompts

- Why does gradient descent on pose fail where gradient descent on volume works?
- Roughly how many orientations does a 7.5° sampling of $SO(3)$ contain, and how
  does that scale with the angular step?
- What does cryoDRGN-AI search for, what does it then refine by gradient, and why
  is "search for pose, gradients for the rest" the wrong summary?
- Name ModelAngelo's three information sources.
- Explain how a density map can become a sequence database query.
- Write the guided-sampling score decomposition CryoBoltz uses.
- Name the failure mode of each map-to-model route.

## Common traps

- **Assuming everything should be differentiable.** A smooth parameterisation of
  a rough objective does not make it optimisable.
- **Estimating poses under a homogeneity assumption, then analysing
  heterogeneity.** The pose error becomes a systematic bias in the conformational
  analysis.
- **Reading good MolProbity scores as validation of a guided model.** The prior
  guarantees chemical plausibility everywhere, including where there was no
  density.
- **Believing a new state found in old data.** It is a hypothesis until the
  module 19 checks pass.
- **Treating in-situ reconstruction as equivalent to purified.** Resolution is
  lower, the environment is crowded, and identification is part of the problem.
- **Forgetting that curation is a method component.** "Works on unfiltered data"
  is a substantive claim precisely because curation encodes human judgement.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| $SO(3)$ orientations at 7.5° | $\sim 3.5\times10^4$ (and $\times 8$ per halving of the step) |
| Scaling with angular step | $\propto \Delta^{-3}$; halving the step is 8× |
| ModelAngelo working range | maps at ~3.5–4 Å or better (up to 80% of deposited residues built at 3.5–4 Å local resolution); manual inspection advised beyond |
| $C_\alpha$–$C_\alpha$ spacing | 3.8 Å |
| CryoBoltz schedule, experimental maps | 100 unguided / 50 global / 25 local / 25 relaxation |
| FSC threshold | 0.143, which is exactly $1/7$ — the full map correlating with truth at 0.5 |

## Productive extension

Take a deposited map and its model, and compute per-residue density correlation
yourself. Then plot it against the model's B-factors and against local
resolution. The three should agree broadly, and the places where they disagree
are the interesting ones — usually regions where the builder made a choice the
density did not force.

Doing this once changes how you read every deposited structure, and it is the
concrete version of the argument this module ends on.
