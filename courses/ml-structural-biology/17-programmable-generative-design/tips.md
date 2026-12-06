# Study guide

## Sort constraints into projection versus guidance

Take a list of design goals and sort each into "can be imposed by projection" or
"needs a guidance gradient":

- $C_3$ symmetry
- Fixed catalytic triad coordinates
- Radius of gyration below 25 Å
- 40% beta-sheet content
- Binds this target with nanomolar affinity
- Contains no cysteines

The first two are projections and work reliably. The middle two are guidance and
work approximately. The fifth is not expressible as either, which is why binder
design needs module 16's machinery. The last is a projection on the sequence
side, imposed at the inverse-folding step.

Doing this sort is the fastest way to internalise what "programmable" does and
does not mean.

## Retrieval prompts

- Why do folded proteins scale nearer $N^{1/3}$ than $N^{1/2}$, which exponent
  does Chroma's prior actually use, and what does encoding it save?
- Why do conditioners compose, and what makes the composition approximate?
- Describe motif scaffolding and name three applications.
- What is self-conditioning, what does its ablation show, and what earlier
  mechanism does it resemble?
- Define designability, diversity and novelty, and explain why each alone is
  gameable.
- Why do unconditional protein generators over-produce helices?

## Common traps

- **Reading "programmable" as unlimited.** A conditioner must be differentiable
  and writable in closed form.
- **Using guidance where projection applies.** For subspace constraints,
  projection is exact and guidance is a worse approximation of the same thing.
- **Reporting designability without temperature.** Low temperature raises
  designability and lowers diversity; the number without the setting is
  uninterpretable.
- **Ignoring secondary-structure composition.** An all-helical output set makes
  high designability much less impressive.
- **Treating scaffolded geometry as function.** Designed enzymes hold their motif
  geometry beautifully and are still orders of magnitude less active than natural
  ones.
- **Missing that generation is only step one.** The backbone still needs a
  sequence (module 15) and the design still needs testing.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Ideal chain scaling | $R_g \propto N^{1/2}$; $R_g = b\sqrt{N/6}$ |
| Folded globular protein scaling | empirically $R_g \approx 2.2 N^{0.38}$ Å; Chroma's prior uses $N^{2/5}$ |
| Cost of an unstructured prior, $N = 300$ | 26.9 Å ideal chain vs 19.2 Å observed — 1.4x in radius, 2.8x in volume |
| Chroma crystal structures | `8TNM` 1.10 Å, `8TNO` 2.36 Å, ~1 Å backbone RMSD to design |
| RFdiffusion's best structural evidence | 2.9 Å cryo-EM of the influenza binder complex (the oligomer work is nsEM class averages) |
| Motif scaffolding success criterion | motif RMSD $\lesssim 1$ Å plus self-consistency; RFdiffusion uses pAE $< 5$ and scRMSD $< 2$ Å, not scTM $> 0.5$ |
| Designed enzyme activity gap | orders of magnitude below natural in $k_{\text{cat}}/K_M$ |

## Productive extension

Generate 200 unconditional backbones with an available design model at two
temperatures, then compute for each set: fraction designable by scTM, secondary
structure composition, and maximum TM-score to the PDB. Plot designability
against diversity. You will produce, in an afternoon, the figure that every design
paper should contain and many do not — and you will see the helix bias directly
rather than being told about it.
