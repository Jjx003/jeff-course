# Study guide

## Rehearse the checklist

Seven questions, applied to any docking or cofolding claim:

1. Pose, affinity, or screening?
2. Re-docking, cross-docking, or apo?
3. Validity reported alongside accuracy?
4. What controls similarity to training — protein, binding site, or ligand?
5. Is accuracy stratified by that similarity?
6. What baseline, given what budget?
7. Was the pocket specified?

Run it on one paper until it is automatic. It takes five minutes per paper and it
catches nearly every overstated claim in this area.

## Retrieval prompts

- Name docking's two components and its standard success criterion.
- Why does a scoring function predict poses better than affinities?
- Define the three docking regimes and rank them by difficulty.
- What space does DiffDock diffuse over, and why does that guarantee valid
  ligand conformers?
- What two things did the PoseBusters analysis find?
- Why is binding-site leakage worse than fold leakage?
- What is the decoy problem in virtual screening benchmarks?
- What accuracy does free energy perturbation achieve, at what cost, and what
  factor in $K_D$ does that correspond to?
- Why does a scoring function's error cancel in pose ranking but not in affinity
  prediction?

## Common traps

- **Reading a pose result as an affinity result.** They are different problems and
  success at one implies little about the other.
- **Comparing re-docking numbers to cross-docking numbers.** Tens of points apart.
- **Assuming post-cutoff means clean.** Pockets and chemotypes are conserved;
  filter on those.
- **Reporting accuracy without validity for a generative method.** Half the
  result.
- **Trusting DUD-E-style enrichment.** A model can score well from ligand
  properties with the protein masked out.
- **Forgetting Vina.** A 2010 program remains a strong baseline and was
  under-used as one for years.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Pose success criterion | RMSD $\le 2$ Å, and PoseBusters-valid |
| Classical docking pose success | ~50–70%, regime-dependent |
| PoseBusters headline | Vina 58%, GOLD 55%, DiffDock 12% (RMSD $\le 2$ Å and PB-valid) |
| Docking score vs affinity correlation | weak, typically $R^2 \lesssim 0.3$ across a series, near zero on hard cases |
| FEP accuracy | ~1–1.5 kcal/mol on congeneric series (RMSE 0.9–1.4 in large validations) |
| 1 kcal/mol of energy error | factor 5.4 in $K_D$ at 298 K |
| FEP cost | GPU-hours to GPU-days per compound pair |
| Ligand pose manifold | $\mathbb{R}^3 \times SO(3) \times \mathbb{T}^m$, $m \lesssim 10$ |
| Screening library sizes | $10^6$–$10^9$ compounds |

## Productive extension

Take a protein with several deposited complexes with different ligands. Re-dock
each ligand into its own holo structure, then cross-dock each into the others.
Plot success rate for both regimes.

The gap you measure is the difference between what benchmarks report and what a
real campaign faces, and it is usually large enough to be startling. It also
gives you a concrete feel for induced fit, which is the thing cofolding models
claim to handle and the thing worth checking that they do.
