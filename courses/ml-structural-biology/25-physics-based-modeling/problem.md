# Ensembles, not structures

A protein at 310 K is not a structure. It is a distribution over structures, and
almost everything a protein does — catalysis, allosteric regulation, transport,
signalling — depends on the shape of that distribution rather than on its mode.

![Ribbon rendering of the two chains in the 4AKE asymmetric unit, side by side in green and blue. Each chain is adenylate kinase in its open apo form: a large helical CORE with two smaller lobes, the LID and the NMP-binding domain, splayed away from it so the active site is exposed](/courses/ml-structural-biology/struct-adk-open-4ake.png)

![Ribbon rendering of the two chains in the 1AKE asymmetric unit, again side by side in green and blue. Each chain is closed around a bound AP5A inhibitor, drawn in ball and stick at the centre, with the LID and NMP lobes folded down over it](/courses/ml-structural-biology/struct-adk-closed-1ake.png)

*The same protein, two entries in the PDB. Adenylate kinase open (`4AKE`, upper)
and closed around a bound inhibitor (`1AKE`, lower). Neither is "the structure";
the molecule interconverts, and the populations and rates are what determine its
function.*

*Two details of how to read these renders, both of which catch people out. First,
each image shows **two copies of the protein** — the contents of the
crystallographic asymmetric unit, in green and blue. Adenylate kinase is a
monomer; the pairing is a packing arrangement, not a dimer, and the conformational
change to look at is within each chain. Second, the conventional description of
adenylate kinase is **three** domains, not two lobes: a large CORE plus a LID and
an NMP-binding domain that both close over the active site. Structure images from
PDBe/RCSB PDB.*

Every method up to this point returns a single structure or an uncalibrated set
of samples. This module is about the methods that aim at the distribution itself,
and about the one property that separates a real answer from a plausible one:
**Boltzmann weights**.

## Learning objectives

By the end of this module you should be able to:

- write the Boltzmann distribution and compute population ratios and rate ratios
  from free energy differences;
- explain why molecular dynamics is sampling-limited rather than accuracy-limited;
- describe how a Boltzmann generator uses exact likelihoods to reweight samples;
- describe BioEmu's construction and what its training data implies about what it
  learned;
- state precisely what "emulating an equilibrium ensemble" does and does not
  guarantee.

## The Boltzmann distribution

The object every method here is trying to sample:

$$p(\mathbf{x}) = \frac{e^{-U(\mathbf{x})/k_BT}}{Z}, \qquad Z = \int e^{-U(\mathbf{x})/k_BT}\,d\mathbf{x}$$

$U$ is the potential energy of a configuration, computed by a **force field** — a
parameterised function including bonded terms, van der Waals, electrostatics, and
either explicit water molecules or an implicit solvent model.

Two consequences you should be able to produce on demand.

**Populations follow free energy differences.** Two states with free energy
difference $\Delta G$ have population ratio

$$\frac{p_A}{p_B} = e^{-\Delta G/RT}$$

Those numbers are the whole module in miniature, so produce them yourself before
reading on: at body temperature, what population does a gap of one $RT$
correspond to, and how accurate must a predicted free energy be to get a
population right within a factor of two?

> **Derivation (free energy to population, with the numbers):** Start from the gas constant: $R = 8.314$ J mol⁻¹ K⁻¹, so at 310 K, $RT = 8.314 \times 310 = 2577$ J/mol $= 2.58$ kJ/mol. (In kcal, $2.577/4.184 = 0.616$ kcal/mol.)
>
> *A gap of one $RT$.* $p_A/p_B = e^{-1} = 0.368$, so the upper state is at **37% of the lower state**. But if the two states are the only options they must sum to one, so the upper state's share of the *total* is $0.368/(1+0.368) = 0.269$, or **27%**. Those are the same physics quoted two ways, and the difference between 37% and 27% is large enough to matter in an argument. This module uses ratios unless it says otherwise.
>
> *Larger gaps.* $6$ kJ/mol is $6/2.577 = 2.33\,RT$, so $e^{-2.33} = 0.098$ — about **10% of the lower state**, or 8.9% of the total. $12$ kJ/mol is $4.66\,RT$, giving $e^{-4.66} = 0.0095$, about **1%** (0.94% of the total).
>
> *Inverting it: how accurate must a prediction be?* An error $\delta$ in $\Delta G$ multiplies the predicted ratio by $e^{\delta/RT}$. For that factor to stay under 2, you need $\delta < RT\ln 2 = 2.577 \times 0.693 = 1.79$ kJ/mol — **0.43 kcal/mol**. Compare that against the few kJ/mol of force-field error in the paragraph below, and against the "roughly 1 kcal/mol" ($= 4.18$ kJ/mol $= 1.62\,RT$, a factor of 5.1 in population) that free-energy calculations quote as their accuracy.
>
> **That last comparison is the one to carry.** The field's standard accuracy claim corresponds to getting populations wrong by a factor of five, and detecting a 1% state experimentally is already hard. The exponential is why nothing about this problem is forgiving.

**Rates follow barrier heights.** By transition state theory,
$k \propto e^{-\Delta G^{\ddagger}/RT}$. An extra $\sim 6$ kJ/mol of barrier is
about a tenfold slowdown; 30 kJ/mol is roughly five orders of magnitude.

Those two relationships are the entire reason this problem is hard. Free energies
enter exponentially, so small errors in energy become large errors in population,
and modest barriers become impassable on simulation timescales.

![Two plots: the upper state's share of the total population on a logarithmic axis against the free energy gap at 310 K, falling from about 27 percent at one RT to about 1 percent at 12 kilojoules per mole; and the factor error in a predicted population ratio against the error in the free energy difference, showing a factor of two at 1.79 kilojoules per mole](/courses/ml-structural-biology/25-boltzmann-populations.svg)

*Both panels are the same exponential seen from two sides. Note that the left
panel plots the upper state's **share of the total**, so one $RT$ reads 27% here
against the 37% quoted above as a **ratio** between the two states — the same
physics, two conventions, and worth checking which one a paper means before
comparing populations. Computed directly from the relations above; regenerate
with `uv run tools/course-figures/ml_structural_biology_figures.py`.*

![Diagram of a free energy curve with a deep ground-state basin and a shallower excited-state basin separated by a barrier, annotated to show that a structure predictor returns a single point near the deepest basin while the free energy gap sets populations and the barrier height sets rates](/courses/ml-structural-biology/25-free-energy-landscape.svg)

*A structure predictor returns a point. Function depends on the gap between
basins, which sets populations, and on the barrier between them, which sets
rates — and no check on populations alone can tell you whether the barrier region
was sampled at all.*

Haemoglobin is the textbook case, and it is worth keeping in mind whenever a
method reports a single structure:

![Ribbon rendering of the human deoxyhaemoglobin tetramer, four globin subunits in green, orange, yellow and blue arranged around a central cavity, each carrying a haem group drawn as a flat ring of sticks with an iron atom at its centre](/courses/ml-structural-biology/struct-haemoglobin-2hhb.png)

*PDB `2HHB`, human deoxyhaemoglobin at 1.74 Å — one point on a landscape with at
least two functionally important basins. Cooperative oxygen binding is a
statement about the relative populations of the tense and relaxed states and how
ligand binding shifts them; no single set of coordinates expresses it. Structure
image from PDBe/RCSB PDB.*

## Why molecular dynamics is sampling-limited

Molecular dynamics integrates Newton's equations with a thermostat, generating a
trajectory whose time-average converges to the Boltzmann average — given enough
time.

The problem is the integration step. Bond vibrations involving hydrogen have
periods around 10 femtoseconds, so the step must be 1–2 fs for stability (or ~4 fs
with constraints and hydrogen mass repartitioning). Reaching one millisecond
therefore takes on the order of $10^{11}$–$10^{12}$ steps, each requiring a full
force evaluation over $10^4$–$10^6$ atoms.

| Timescale | Steps at 2 fs | Feasibility |
|---|---|---|
| 1 ns | $5\times10^5$ | Trivial |
| 1 µs | $5\times10^8$ | Routine on a GPU, hours to days |
| 1 ms | $5\times10^{11}$ | Special-purpose hardware or very large aggregate compute |
| 1 s | $5\times10^{14}$ | Out of reach |

Meanwhile the processes that matter — domain motions, loop rearrangements
gating a binding site, folding of anything but the fastest proteins, ligand
unbinding — occur on microseconds to seconds. A trajectory that never crosses a
barrier tells you nothing about the state on the other side, and worse, it
produces confident-looking statistics for the basin it is stuck in.

The reference point from module 2's theory notes: Lindorff-Larsen et al. (2011)
observed repeated folding and unfolding of twelve *fast-folding* proteins on
special-purpose hardware, up to a millisecond. Twelve proteins, selected for
folding quickly, on a machine built for the purpose. That is what brute force
buys.

The field's response has been enhanced sampling — replica exchange, metadynamics,
umbrella sampling, Markov state models built from many short trajectories — all
of which help and all of which require choosing collective variables or investing
substantial expertise per system.

And underneath the sampling problem sits a second one: the force field is
approximate. Even with perfect sampling, computed free energies carry force-field
error of a few kJ/mol, which is the same size as the differences being resolved.

## Boltzmann generators

Noé, Olsson, Köhler and Wu (Science 2019) proposed the idea that reframes the
problem: instead of simulating a trajectory, **learn to sample directly, then
correct the sampling by reweighting**.

The construction:

1. Train a **normalizing flow** $f_\theta$ mapping a Gaussian latent to
   configuration space. Because it is a flow, you get the exact density
   $q_\theta(\mathbf{x})$ of every sample from the change-of-variables formula
   (module 11).
2. Sample independently — no trajectory, no barriers to cross. Latent samples map
   to configurations in different basins with no need to travel between them.
3. **Reweight.** You know the target up to a constant,
   $p(\mathbf{x}) \propto e^{-U(\mathbf{x})/k_BT}$, and you know your sampling
   density exactly. So assign each sample an importance weight

$$w(\mathbf{x}) = \frac{e^{-U(\mathbf{x})/k_BT}}{q_\theta(\mathbf{x})}$$

and compute weighted averages, which are **asymptotically unbiased estimates of
Boltzmann averages** regardless of how imperfect $q_\theta$ is.

**Key idea:** The generative model does not have to be right. It has to be a
decent *proposal* whose support covers the target, and the reweighting fixes the
rest. That is what distinguishes a Boltzmann generator from every other
generative ensemble method in this track: it has a route to correctness that
does not depend on the network being correct. Every other method in this module
is correct only to the extent that its training data was, and that difference —
not accuracy on any benchmark — is the reason the architecture constraints of a
flow are worth accepting.

The limitations are equally real:

- **Exact likelihood is required**, which is what makes a flow architecture and
  its constraints worth accepting. The strict statement is that a diffusion
  model's *training objective* is a bound, not a density — but its likelihood is
  recoverable by integrating the probability-flow ODE together with the
  divergence of its vector field. What rules that out in practice is cost and
  error: one full trajectory plus a divergence estimate per sample, with
  discretisation error entering the very quantity you wanted exactly. A flow
  returns the density in the pass that produced the sample.
- **Weight variance is the killer.** If $q_\theta$ misses a region where $p$ has
  mass, a handful of samples carry enormous weight and estimates become
  high-variance and effectively wrong. The diagnostic is effective sample size,
  and it degrades badly as system size grows.
- **Scaling is hard.** Demonstrations have concentrated on small systems, and
  reaching protein scale with acceptable weight variance is the open problem.

## BioEmu

Lewis et al. (Science 2025) attack the same target with a different bargain:
give up exact reweighting, and buy scale.

**What it is.** A generative model over protein backbone structures conditioned
on sequence, designed to emulate the *equilibrium ensemble* — sampling in minutes
on a GPU what would require years of molecular dynamics.

**The training data is the argument**, and it is a three-part mixture:

1. **Predicted structures from the AlphaFold database** — roughly 160,000
   structures across about 50,000 clusters, teaching what protein structures look
   like, the same prior every model in this track uses.
2. **A very large molecular dynamics dataset** — over 200 milliseconds of
   aggregate simulation across many systems, teaching what *fluctuation* looks
   like: which regions move, how far, in what correlated patterns. Note that the
   trajectories are not used raw: they are **reweighted with Markov state models**
   toward equilibrium populations first, which matters for the argument below.
3. **Experimental folding stability data** — folding free energies from the
   mega-scale mutational stability measurements of Tsuboyama et al. (over 500,000
   measurements), teaching the model something the other two sources cannot.

The third component is the interesting one. Structures and simulations both come
from models — an AlphaFold structure is a prediction, MD is generated by a force
field. Experimental $\Delta G$ values are direct measurements of the quantity the
ensemble is supposed to predict. Fine-tuning against them is a way of correcting
force-field bias with experiment, and it is the piece that makes the free-energy
claims credible rather than circular.

**What is reported.** Recovery of folding free energies to within roughly a
kcal/mol — the paper's figure is a mean absolute error near 0.76 kcal/mol with
correlation above 0.6, which by the derivation above is a factor of about 3.5 in
population; emulation of cryptic pockets that open transiently and matter for drug
discovery; unfolded and partially disordered states; and large domain
rearrangements of the kind adenylate kinase undergoes in the figures above. All
at a compute cost per system that is many orders of magnitude below the
corresponding simulation.

## What emulation guarantees

Here is the argument the seminar should have.

**BioEmu does not sample the Boltzmann distribution.** It samples a learned
distribution fitted to approximate it, with no reweighting available because
there is no exact likelihood. When it is right, it is right because the training
data was informative and the model generalised — not because of any correctness
property of the method.

**The training data determines the failure modes.** Where the MD training data
was converged and the force field good, the model can be right. Where the MD was
unconverged — which is precisely the slow-transition systems that are hardest and
most interesting — the model learns the unconverged statistics. And it will
reproduce them quickly and confidently.

The Markov-state-model reweighting is worth knowing about here, because it
sharpens this objection rather than answering it. BioEmu does not train on raw
trajectory frequencies; it reweights the trajectories toward equilibrium
populations using MSMs built from them. That is the right thing to do and it is
also a *model-based* correction: an MSM estimated from trajectories that never
crossed a barrier cannot tell you about the far side of it. So the correction
improves the statistics within the sampled region and leaves the
unsampled-region problem exactly where it was.

**The stability fine-tuning is a partial answer.** Experimental $\Delta G$ pins
down the folded-versus-unfolded balance using real measurements, which is a
genuine correction to force-field bias for that particular quantity. It does not
constrain the relative populations of two folded conformations, which is what you
want for allostery or cryptic pockets.

**How you would tell.** Independent experimental observables — NMR order
parameters and relaxation dispersion, hydrogen–deuterium exchange, SAXS profiles,
room-temperature crystallography, single-molecule FRET — computed from the
predicted ensemble and compared against measurement. These are independent of both
the PDB and the force field, and they are the evidence that would settle it.
Reported comparisons of this kind are the ones to weight most heavily in any
ensemble paper.

**Why it may still be the right trade.** For screening — which of a thousand
proteins has a cryptic pocket worth pursuing — being approximately right in
minutes beats being rigorously right in years, because the output is a hypothesis
for experiment rather than a final answer.

**Pitfall:** The failure mode is treating emulated populations as measurements.
Note how little protects you: the output is a set of structures with
populations attached, formatted exactly like the output of a converged
simulation or a quantitative experiment, with nothing in it marking which
regions the training data constrained. A number reported to two significant
figures from a model with no correctness guarantee reads identically to one from
a model that has one, and only the method section tells them apart.

## Recap

- The Boltzmann distribution ties populations to free energy differences and
  rates to barriers, both exponentially, so small energy errors become large
  population errors.
- Molecular dynamics is sampling-limited: femtosecond steps against
  microsecond-to-second processes, plus force-field error of the same magnitude as
  the differences of interest.
- Boltzmann generators sample independently from a flow and importance-reweight
  using exact likelihoods, giving asymptotically unbiased Boltzmann averages —
  limited by weight variance and by scaling.
- BioEmu trades reweighting for scale, training on predicted structures, a very
  large MSM-reweighted MD corpus, and experimental folding stabilities, and
  reports free energies within
  about a kcal/mol at minutes per system.
- Emulation inherits the biases of its training simulations and has no internal
  correctness guarantee; independent experimental observables are the evidence
  that matters.

Next: what all of this means where it meets drug discovery.
