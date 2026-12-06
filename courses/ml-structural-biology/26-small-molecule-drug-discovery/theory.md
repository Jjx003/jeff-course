## Why scoring functions fail at affinity

Docking's pose accuracy versus affinity failure is a persistent pattern with
specific causes, and understanding them tells you what a learned method would
have to fix.

**Pose prediction is a ranking problem within one system.** You need the scoring
function to prefer the right pose over the wrong poses *of the same ligand in the
same pocket*. Many error terms are common to all those poses and cancel.

**Affinity prediction is a comparison across systems.** Now the errors do not
cancel, and the missing physics dominates:

- **Desolvation.** Binding buries surface and displaces water from both partners.
  Computing that free energy properly requires treating water explicitly;
  empirical scoring functions use a surface-area term.
- **Entropy.** The ligand loses translational, rotational, and conformational
  freedom. The translational–rotational cost is large ($+20$ to $+40$ kJ/mol) and
  roughly constant, so it cancels in comparisons — but the conformational term
  depends on the ligand's rotatable bonds and does not.
- **Protein flexibility.** A rigid receptor cannot express induced-fit costs,
  which vary by ligand.
- **Water networks.** A structured water bridging protein and ligand can
  contribute several kJ/mol, and displacing a well-ordered water can be favourable
  or unfavourable depending on how well-ordered it was.
- **Protonation and tautomers.** Which ionisable groups are charged at the binding
  pH, and which tautomer binds, can change the answer entirely and are usually
  guessed.

Free energy perturbation addresses all of these by simulating explicitly, which
is why it achieves roughly 1–1.5 kcal/mol on congeneric series and why it costs
GPU-hours to GPU-days per compound pair. It is also why FEP is used late in
optimisation on tens of compounds rather than early on millions.

A learned affinity model that generalised across chemotypes would have to
implicitly capture all of the above. That it has not yet happened is unsurprising,
though the reason is not a simple shortage of rows. BindingDB alone holds on the
order of three million measurements as of late 2026. The problems are that they are aggregated
across assays run under different conditions and so are not mutually calibrated;
that only a small minority come with a structure of the complex; and that they
are heavily biased toward optimised compounds within a handful of well-studied
target families. The usable, structure-paired, chemotype-diverse subset is far
smaller than the headline count, which is the number that actually bounds what a
model can learn.

## The decoy problem in virtual screening benchmarks

Virtual screening evaluation has a pathology worth knowing because it produces
impressive-looking results from nothing.

The standard setup: for a target, take known actives and add many presumed
inactive "decoys". Measure enrichment — what fraction of actives appear in the
top-ranked 1%.

The problem is that decoys are typically chosen to be *property-matched but
topologically dissimilar* to the actives. This creates an artefactual signal:
actives share chemotypes with each other and decoys do not, so a model can
achieve high enrichment by recognising the actives' chemotype rather than by
modelling binding. Analyses of DUD-E and similar sets have shown that machine
learning models trained on them can perform well using ligand information alone,
with the protein masked out entirely.

Better practice:

- **Property-matched decoys** in every dimension you can measure, so molecular
  weight and logP carry no signal.
- **Experimentally confirmed inactives** rather than presumed ones, where
  available.
- **Scaffold-split evaluation** — hold out entire chemotypes, so recognising a
  familiar scaffold does not help.
- **Prospective validation** — screen, buy, test. Slow, expensive, and the only
  form that fully settles the question.

The parallel to module 8 is exact: the benchmark's construction determines what
the number means, and a model can score well by exploiting structure in the
benchmark rather than in the biology.

## Torsional diffusion: why the pose manifold is the right space

DiffDock's representational choice is worth appreciating independently of the
benchmark controversy, because it is good and it transfers.

A ligand's conformational freedom, once bond lengths and angles are fixed at
their ideal values, is exactly its rotatable torsions. So the space of
physically distinct poses is

$$\mathbb{R}^3 \times SO(3) \times \mathbb{T}^m$$

for $m$ rotatable bonds — typically $m \le 10$, so the whole space is
low-dimensional. Diffusing here rather than in $\mathbb{R}^{3N}$ over all atom
coordinates has two consequences:

- **Bond lengths, angles and chirality cannot go wrong**, because they are held
  fixed by construction rather than predicted.
- **The dimensionality is tiny**, so sampling is efficient and the model can be
  small.

It is tempting to conclude from the first bullet that every sample must therefore
be physically valid. **It does not follow, and the PoseBusters result is the
counterexample.** Fixing internal covalent geometry says nothing about where the
ligand ends up relative to the protein, and several of the PoseBusters checks —
protein–ligand steric clash, clashes with cofactors and retained waters, internal
clash between distant parts of a flexible ligand, and internal energy far above a
relaxed conformer — can all fail on a molecule whose bonds are perfect. DiffDock
*is* the torsional-diffusion method, and it is precisely the one whose near-native
poses failed validity at a high rate, while Vina and Gold lost only a couple of
points.

The correct lesson is narrower than "manifolds give you chemistry for free":
choosing the right manifold eliminates one family of failures completely, and
leaves the rest untouched.

This is the same principle as AlphaFold2's frames (module 6): parameterise by the
actual degrees of freedom and get chemistry for free. The general lesson is that
the choice of manifold is usually a more consequential design decision than the
choice of network.

## What a validity check actually checks

The PoseBusters suite, itemised, since "physically valid" is vague:

**Intramolecular, ligand only:**
- Bond lengths and angles within tolerance of reference values
- Aromatic rings planar
- Double-bond stereochemistry preserved
- Tetrahedral chirality preserved
- No internal steric clashes
- Energy of the pose not absurdly above a relaxed conformer's

**Intermolecular:**
- No protein–ligand steric clashes
- No clashes with cofactors, metals or crystallographic waters retained
- Chemical identity preserved relative to the *input* molecule — same formula,
  same stereochemistry, molecule not fragmented

Note that **none of these compare against the true pose**. They are checks a
chemist could apply to a proposed structure with no answer key, which is what
makes them usable prospectively. That is their real value: on a novel target with
no crystal structure, you cannot compute RMSD, but you can check validity.

## The state of the field, honestly

A summary worth having, because it is easy to come away from the literature with
an inflated or deflated picture.

**Genuinely improved since 2020:** blind pose prediction without a specified
pocket; handling of cofactors, metals and covalent modifications; joint
prediction of complexes without a receptor structure; speed at which a structural
hypothesis can be produced.

**Not yet solved:** affinity prediction that generalises across chemotypes;
virtual screening that reliably beats simpler baselines prospectively;
prediction of selectivity across a protein family; anything requiring the
ensemble rather than a single bound pose.

**The evaluation lesson**, which is the transferable one: a field that adopted a
convenient benchmark (PDBBind) developed methods optimised for it, reported large
gains, and had those gains substantially retracted by a better benchmark. The
sequence took about eighteen months. It is the most instructive recent episode in
this field, and the reason module 8 sits where it does in this track.
