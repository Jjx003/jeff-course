# Study guide

## Make the exponential automatic

At 310 K, $RT \approx 2.6$ kJ/mol $\approx 0.62$ kcal/mol. Convert until these are
instant:

- $\Delta G = 6$ kJ/mol → population ratio about 10:1.
- $\Delta G = 12$ kJ/mol → about 100:1.
- "Within 1 kcal/mol" → $1.6\,RT$ → a factor of about 5 in population.
- A 30 kJ/mol barrier → roughly five orders of magnitude slower than barrierless.

The third line is the one to carry into every ensemble paper you read. It is the
honest translation of the field's standard accuracy claim.

## Retrieval prompts

- Write the Boltzmann distribution and the population-ratio and rate formulas.
- Why must the MD integration step be 1–2 fs, and how many steps is a
  millisecond?
- Why is an unconverged trajectory worse than no trajectory in a specific way?
- Write the Boltzmann generator importance weight and explain why the network
  does not have to be correct.
- What is effective sample size and why does it collapse with system size?
- Name BioEmu's three training data sources and say what each contributes.
- Which experimental observable would most sharply test a learned ensemble, and
  why?

## Common traps

- **Treating a generative model's sample frequencies as populations.** Without
  reweighting there is no guarantee they correspond to Boltzmann weights.
- **Assuming MD is ground truth.** It has force-field error of the same size as
  the differences being resolved, plus convergence problems.
- **Reading "within 1 kcal/mol" as precise.** It is a factor of five in
  population.
- **Confusing an ensemble with a trajectory.** Independent samples give
  equilibrium properties only.
- **Mixing kJ and kcal.** Check every number's units before comparing.
- **Forgetting that the hardest systems are the ones with the worst training
  data.** Slow transitions are exactly where MD fails to converge.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| $RT$ at 310 K | 2.6 kJ/mol, 0.62 kcal/mol |
| kcal to kJ | ×4.184 |
| MD timestep | 1–2 fs (up to ~4 fs with constraints) |
| Steps for 1 ms | $\sim 5\times10^{11}$ |
| Factor of 2 in population | 1.79 kJ/mol at 310 K (1.72 at 298 K) |
| Factor of 10 in population | 5.93 kJ/mol at 310 K (5.71 at 298 K) |
| BioEmu free-energy accuracy | MAE ~0.76 kcal/mol, correlation >0.6 — a factor of ~3.5 in population |
| BioEmu MD corpus | >200 ms aggregate, MSM-reweighted toward equilibrium |
| BioEmu stability data | >500,000 measurements (Tsuboyama et al., Nature 2023) |
| Relaxation dispersion sensitivity | minor states down to ~0.5% |

## Productive extension

Take a protein with published NMR relaxation dispersion data — one where a minor
conformational state is known with a measured population and exchange rate.
Generate an ensemble with an available method and ask: does the minor state
appear at all, and if so at what frequency?

This is the sharpest test in the module and almost nobody runs it. Whatever you
find is worth knowing: agreement would be strong evidence for the method, and
disagreement locates precisely where the learned distribution departs from the
physical one. Either way it makes a good final project.
