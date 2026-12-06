# Deeper theory: ensembles, energetics, and identifiability

## One sequence does not imply one immune-facing shape

Proteins occupy conformational ensembles. Loop motion, domain opening, membrane
orientation, pH, glycosylation, proteolysis, and binding partners can change which
epitopes are exposed.

**Key idea:** an epitope has an occupancy, not just an address. A predicted
dominant fold is a model of the most populated state, which is not the same as a
model of time-dependent immune accessibility — an antibody can neutralize
through a state the ensemble visits a few percent of the time.

For an immune claim, ask whether recognition depends on a stable surface, a rare
open state, a transient intermediate, or a modified form. The relevant experiment
may require cryo-EM, crystallography, NMR, hydrogen-deuterium exchange, crosslinking,
or kinetic measurements rather than another static prediction.

## Geometry and energetics are related but not interchangeable

A plausible interface may still bind weakly because solvent, entropy, protonation,
electrostatics, and conformational reorganization contribute to free energy.
Conversely, two complexes with similar affinity can differ in on-rate, off-rate,
force sensitivity, or geometry of receptor clustering.

This reconnects to module 3: $K_D=k_{off}/k_{on}$ summarizes an equilibrium
ratio, while immune function can depend on the separate rates and on multivalent
cellular organization. How large an energetic error does a modest affinity error
represent?

> **Derivation (free energy per factor of ten in $K_D$):** Binding free energy
> is $\Delta G = RT\ln K_D$ with $K_D$ expressed relative to 1 M. At 310 K,
> $RT = 8.314 \times 310 = 2577\ \text{J mol}^{-1} = 2.58\ \text{kJ mol}^{-1}$,
> so one factor of ten in $K_D$ is
>
> $$RT\ln 10 = 2.58 \times 2.303 = 5.93\ \text{kJ mol}^{-1} \approx 1.4\ \text{kcal mol}^{-1}.$$
>
> A 1,000-fold affinity change — the difference between a useful antibody and a
> useless one — is therefore under 18 kJ/mol, roughly two or three hydrogen
> bonds' worth. That is why a structural model cannot rank candidates by
> affinity: the energy differences that decide immune function are smaller than
> the error of any current geometric score.

## Structural non-identifiability

**Pitfall:** reading "mutation abolished binding" as "this residue contacts
the antibody." Five mechanisms fit that result equally well — direct contact
loss, local rearrangement, global misfolding, altered post-translational
modification, or reduced expression — and only the first supports the structural
claim.

The discriminating design
uses multiple mutations, expression and fold controls, orthogonal binding methods,
and functional rescue.

The principle matches the rest of the course: a measurement becomes mechanistic
when an intervention distinguishes plausible causal paths.

## Design is multi-objective

An immune binder may need affinity, specificity, breadth, solubility, stability,
low aggregation, manufacturability, suitable Fc behavior, and low immunogenicity.
Optimizing one property can damage another. Sequence models, structure predictors,
and inverse-folding tools can prioritize candidates, but the objective function
must be tied to the intended immune product and tested iteratively.
