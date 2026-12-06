## The hydrophobic effect, mechanically

The dominant driving force for folding is worth understanding properly, because
it is entropic in a counterintuitive way and it explains the shape of essentially
every globular protein.

Water molecules hydrogen-bond to each other in a fluctuating tetrahedral
network. Insert a nonpolar solute — a leucine side chain, say — and the waters
at its surface cannot hydrogen-bond in the direction of the solute. They
reorganise into a more ordered shell to preserve their bonding with each other.
That ordering costs entropy.

Now bury two nonpolar side chains against each other. The two hydration shells
merge into one smaller surface, releasing ordered water back into bulk. Solvent
entropy rises. The free energy drops by roughly $0.1$ kJ/mol per Å² of buried
nonpolar surface. A leucine or phenylalanine side chain exposes something like
130–160 Å², so burying one contributes on the order of $13$–$16$ kJ/mol — which,
set against a total stability of 20–60 kJ/mol, is why a single core mutation can
unfold a protein.

Consequences visible in almost every structure:

- **A hydrophobic core.** Nonpolar residues (V, L, I, F, M, W, A) are enriched in
  the interior; charged residues (D, E, K, R) on the surface.
- **Membrane proteins are inside-out.** In a lipid bilayer the environment is
  nonpolar, so the pattern inverts: hydrophobic residues face outward.
- **Hydrophobicity patterns are predictable from sequence alone.** A periodicity
  of 3.6 residues in hydrophobicity indicates an amphipathic $\alpha$-helix;
  alternating hydrophobicity indicates a $\beta$-strand with one face buried.
  This periodicity was the basis of pre-ML secondary-structure prediction, and
  it is one of the first things a protein language model learns.

Note that the temperature dependence is strange: the hydrophobic effect
*weakens* at low temperature, which is why some proteins undergo **cold
denaturation**. Any model claiming to capture folding thermodynamics should
reproduce this, and essentially none of the learned ones are tested on it.

## Levinthal with better numbers

The classic estimate is deliberately crude. A tighter version changes the
exponent but not the conclusion.

Ramachandran analysis shows that backbone $(\phi, \psi)$ is confined to a few
allowed basins — roughly speaking $\alpha_R$, $\beta$, and $\alpha_L$ — with
$\alpha_L$ rare for non-glycine residues. So call it $\sim 2$–$3$ effective
backbone states per residue rather than a continuum. Side-chain rotamers add
another factor of $\sim 3$ per residue for the residues that have them.

Redo the count for $L = 100$ with those tighter numbers, letting about 80 of the
100 residues carry a side chain with rotamers:

> **Derivation (tighter counts):** Backbone only, 2.5 states per residue:
> $2.5^{100} = 10^{100\log_{10}2.5} = 10^{39.8} \approx 10^{40}$. Adding three
> rotamers for each of 80 side chains multiplies by
> $3^{80} = 10^{80\log_{10}3} = 10^{38.2}$, so
>
> $$N_{\text{backbone}} \approx 10^{40}, \qquad N_{\text{all-atom}} \approx 10^{40} \times 3^{80} \approx 10^{78}.$$
>
> At $10^{13}$ conformations per second even the smaller number needs
> $10^{27}$ s, or about $3\times10^{19}$ years.

**Key idea:** Even the tightest reasonable bound leaves the exhaustive-search
time absurd. No refinement of the counting rescues the flat-landscape
assumption; only the landscape's shape can.

There is a modern echo worth noticing. When a design paper reports that it
searched $10^{6}$ candidates out of $20^{60}$ possible sequences, the ratio is
meaningless on its own. What matters is the hit rate under the objective being
used, which is an empirical quantity. Combinatorial denominators are rhetorical
devices, not measurements.

## Reading a free-energy landscape figure

Landscape diagrams appear throughout this track — in the folding literature, in
molecular dynamics papers, and in every ensemble-generation paper from module 25.
They are drawn with conventions that are easy to misread.

- **The vertical axis is free energy, not potential energy.** It already includes
  entropy at a given temperature. A basin is wide because many microstates map to
  it, and that width is part of why it is favourable.
- **The horizontal axis is a reaction coordinate or a projection**, often onto
  one or two collective variables (radius of gyration, fraction of native
  contacts $Q$, or the first few principal components). The real landscape is
  $3N$-dimensional. Two minima that look adjacent in the projection may be
  separated by a large barrier in the full space, and a barrier that looks large
  may be an artefact of a bad projection.
- **Barrier heights map to rates exponentially.** By transition state theory,
  $k \propto e^{-\Delta G^{\ddagger}/RT}$. At 300 K, an extra $\sim 6$ kJ/mol of
  barrier slows a process by roughly $10\times$. This is why molecular dynamics
  is sampling-limited: a $60$ kJ/mol barrier corresponds to a process on the
  order of milliseconds, and a plain MD trajectory reaches microseconds.
- **Populations follow the Boltzmann distribution.** Two states differing by
  $\Delta G$ have population ratio $e^{-\Delta G / RT}$. A state $2\,RT$ above the
  minimum is populated at about 13% of the minimum's population; at $5\,RT$,
  under 1%. This is the arithmetic behind "the second conformation is real but
  you will not see it in a crystal".

Both exponentials in that list are worth checking once, with $RT = 2.49$ kJ/mol
at 300 K.

> **Derivation (populations and rates from free energies):** Populations:
> $e^{-2} = 0.135$ and $e^{-5} = 0.0067$, the 13% and "under 1%" above. (As a
> fraction of a two-state system rather than a ratio, $2\,RT$ gives
> $1/(1+e^{2}) = 12\%$.) Rates: in transition-state theory
> $k = \kappa\,(k_BT/h)\,e^{-\Delta G^{\ddagger}/RT}$, so adding
> $6$ kJ/mol of barrier multiplies the rate by $e^{-6/2.49} = e^{-2.4} \approx 1/11$.
> With the Eyring prefactor $k_BT/h \approx 6\times10^{12}\ \text{s}^{-1}$ and
> $\kappa = 1$, a $60$ kJ/mol barrier gives
> $k \approx 6\times10^{12} \times e^{-24.1} \approx 2\times10^{2}\ \text{s}^{-1}$,
> a timescale of about 5 ms. The prefactor is the soft part: for large
> conformational changes the effective prefactor is usually much smaller than
> $k_BT/h$, which only makes the process slower.

## Where the folding literature's language survives in ML papers

Several terms carry over, sometimes with drift.

| Term | Original meaning | How ML papers use it |
|---|---|---|
| Native state | Global free-energy minimum under physiological conditions | The deposited PDB structure, whatever conditions it was determined under |
| Ensemble | The Boltzmann-weighted distribution over conformations | Any set of sampled structures, sometimes without weights |
| Contact | Two residues within a cutoff (commonly 8 Å between $C_\beta$ atoms) | Same, but cutoffs vary; check the definition before comparing numbers |
| Frustration | Conflict between local and global energetic preferences | Rarely used; the concept survives as "designability" |
| Foldability | Whether a sequence reaches its target quickly and reliably | Often silently assumed for designed sequences, and a real failure mode |

The gap between rows 1 and 2 of that table is the source of a lot of confusion.
When a paper says it "generates the native ensemble", ask whether the samples
carry Boltzmann weights or are merely a diverse set. Module 25 makes this the
central question.

## Two experiments worth knowing

**Fast-folding proteins and the millisecond barrier.** Lindorff-Larsen et al.
(Science 2011) ran unbiased all-atom molecular dynamics on twelve small
fast-folding proteins on the Anton special-purpose supercomputer, observing
repeated folding and unfolding events on trajectories up to a millisecond. This
is the reference point for what brute-force physics can do: twelve small
proteins, purpose-built hardware, and the systems were selected for folding
quickly. It is the baseline every generative ensemble method (module 25)
implicitly compares against.

**$\phi$-value analysis.** Fersht's method for probing the folding transition
state: mutate a residue, measure the change in folding rate and in equilibrium
stability, and take the ratio. $\phi \approx 1$ means the residue's native
contacts are already formed at the transition state; $\phi \approx 0$ means they
are not. This produced the field's only residue-resolved experimental data about
folding *pathways* — which is to say, about question 2. Notably, no current
learned model is evaluated against $\phi$-values. That is an open opportunity
rather than an oversight to criticise.
