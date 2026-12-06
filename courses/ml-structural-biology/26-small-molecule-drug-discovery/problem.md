# Small molecules

Most drugs are small molecules, so the question "where and how tightly does this
compound bind this protein" is where structural biology meets the largest
industry that uses it. It is also the area where this field's benchmark claims
have been most sharply contested, and the story of how that happened is worth
knowing in detail — it is the best worked example of module 8's leakage problem
in the literature.

![Diagram contrasting classical docking, which samples ligand poses and scores them with a physics-derived function, against cofolding, which generates protein and ligand coordinates jointly from sequence and chemical structure](/courses/ml-structural-biology/26-docking-cofolding.svg)

*Two framings of the same question. Docking searches poses against a fixed
receptor; cofolding generates the complex. They fail differently, and they are
evaluated on benchmarks that flatter both.*

## Learning objectives

By the end of this module you should be able to:

- describe classical docking's two components and its standard success metric;
- distinguish re-docking, cross-docking and apo docking, and say why the
  distinction dominates reported results;
- explain what the PoseBusters analysis found and why it mattered;
- explain the difference between pose prediction, affinity prediction, and
  virtual screening;
- read a docking or cofolding benchmark claim critically.

## Classical docking

Two components, unchanged in structure for thirty years.

**Sampling.** Generate candidate poses of the ligand in the binding site:
position, orientation, and the ligand's rotatable torsions. The receptor is
usually held rigid, sometimes with a few flexible side chains. Search is by
genetic algorithms, Monte Carlo, or systematic enumeration.

**Scoring.** Rank poses with a function approximating binding free energy —
typically empirical, combining van der Waals, hydrogen bonding, hydrophobic
burial, torsional entropy, and desolvation terms, with weights fitted to known
complexes.

**The standard metric** is the fraction of cases where the top-ranked pose is
within 2 Å RMSD of the crystallographic pose. AutoDock Vina, Glide and GOLD have
been the reference implementations for years.

![Ribbon rendering of the SARS-CoV-2 main protease, a beta-barrel catalytic region on the left joined by a long loop to a helical domain on the right, with a peptide-like inhibitor drawn as an orange ball-and-stick chain threading through the substrate groove](/courses/ml-structural-biology/struct-mpro-inhibitor-6lu7.png)

*What "the pose" means: PDB `6LU7`, the SARS-CoV-2 main protease with the
covalent inhibitor N3 at 2.16 Å. The 2 Å criterion is a statement about the
orange atoms only — how far the predicted ligand sits from where the experiment
found it, after the protein has been superposed. It says nothing about whether
the compound would bind tightly, or at all. Structure image from PDBe/RCSB PDB.*

**What docking is known to be good and bad at.** Pose prediction, given the right
pocket and a reasonably rigid receptor, works: success rates around 50–70% are
typical on standard sets. **Affinity prediction is much worse** — the correlation
between docking score and measured affinity is famously weak — typically below
$0.3$ in $R^2$ across a chemical series, and not reliably above zero on the hard
cases.

Why should one scoring function be decent at the first task and near-useless at
the second, when both are the same function evaluated on the same complex? The
answer is not "affinity is harder" but something sharper about which errors
cancel.

> **Derivation (why pose ranking survives a bad scoring function and affinity does not):** Write the score as the truth plus an error that splits into a part depending on the system and a part depending on the pose:
> $$S(\text{pose}, \text{system}) = \Delta G_{\text{true}}(\text{pose}, \text{system}) + \varepsilon_{\text{sys}}(\text{system}) + \varepsilon_{\text{pose}}.$$
> The system-dependent term collects everything the function gets systematically wrong about *this* protein and *this* ligand: desolvation of this pocket, the conformational entropy this ligand loses, this ligand's protonation state, the water network displaced here.
>
> *Pose ranking* compares two poses of one ligand in one pocket. Subtracting, $\varepsilon_{\text{sys}}$ cancels exactly — it is the same system on both sides. What remains is $\varepsilon_{\text{pose}}$, which is dominated by steric complementarity, the one thing an empirical function is genuinely good at. So pose ranking works.
>
> *Affinity prediction* compares ligand A in pocket P against ligand B in pocket Q, and now $\varepsilon_{\text{sys}}$ does **not** cancel — it differs between the two systems and enters the comparison directly. Since the system-dependent terms are the large and badly-modelled ones, they dominate.
>
> *Translate the residual into affinity.* From $\Delta G = RT\ln K_D$ (module 16), an energy error $\delta$ multiplies the predicted $K_D$ by $e^{\delta/RT}$. At 298 K, $RT = 2.48$ kJ/mol $= 0.59$ kcal/mol, so **1 kcal/mol of error is a factor of 5.4 in $K_D$**, and 2 kcal/mol is a factor of 29. Empirical scoring functions carry errors of several kcal/mol between systems, which is two to three orders of magnitude in $K_D$ — hence $R^2$ near zero.
>
> **This also explains why free-energy perturbation is organised the way it is.** FEP computes the free-energy *difference* between two closely related ligands in the same pocket, by alchemically morphing one into the other. That is deliberately the comparison in which $\varepsilon_{\text{sys}}$ cancels, which is why FEP is reliable on a congeneric series and much less so across chemotypes.

That gap between "found the pose" and "can rank compounds" is worth carrying, and
the error-cancellation argument is the reason it exists.

## The three docking regimes

This distinction explains most of the variance in reported numbers, and it is
frequently blurred.

| Regime | Receptor structure used | Difficulty |
|---|---|---|
| **Re-docking** | The holo structure from the same complex, ligand removed | Easiest — the pocket is already shaped around this ligand |
| **Cross-docking** | A holo structure from a *different* ligand of the same protein | Harder — the pocket has the wrong induced fit |
| **Apo docking** | The unbound structure | Hardest — the pocket may be partly closed |

Re-docking is what most benchmarks report and it is not the task anyone actually
faces. In a real campaign, you have a structure with some other ligand in it, or
none, and you want to place a new compound. Induced fit — the receptor
rearranging to accommodate the ligand — is exactly what re-docking hides.

When you read "X% success at 2 Å", the first question is which regime, and the
answer changes the number by tens of points.

## DiffDock and the generative turn

Corso et al. (ICLR 2023) reframed docking as generative modelling. Rather than
sampling poses and scoring them, learn a diffusion model over the **pose
manifold**: the product of translations $\mathbb{R}^3$, rotations $SO(3)$, and
torsion angles (a torus $\mathbb{T}^m$ for $m$ rotatable bonds).

This is an elegant application of module 12's manifold diffusion — the space is
low-dimensional and exactly the space of physically distinct poses, so the model
never wastes capacity on distorted bonds, angles or chirality. Hold on to the
qualifier "internally": it will matter shortly. A separate confidence model ranks
the samples.

Reported results on the standard PDBBind benchmark were a large improvement over
classical docking, and the paper was influential.

Then the benchmark was examined.

## The PoseBusters result

Buttenschoen, Morris and Deane (Chemical Science 2024) built a test set
deliberately designed to avoid the problems in PDBBind — complexes released after
the deep-learning methods' training cutoffs, with quality filtering — and added a
suite of **physical and chemical validity checks**: chemical identity preserved
relative to the input molecule, bond lengths and angles, stereochemistry,
aromatic ring planarity, internal clashes, and clashes with the protein,
cofactors and retained waters.

Two findings, both important.

**On a genuinely held-out set, deep-learning docking methods did not beat
classical docking.** AutoDock Vina — a program from 2010 — came out ahead, and
not narrowly. On the PoseBusters benchmark set, scoring poses as correct only if
they are both within 2 Å RMSD *and* chemically valid, AutoDock Vina reached 58%
and GOLD 55%, against **12% for DiffDock**, the best deep-learning method
tested. DiffDock's RMSD-only rate was around 38%, so enforcing validity removed
roughly two-thirds of its apparent successes, while the classical programs lost
a couple of points. The large gains on PDBBind had been substantially
attributable to the benchmark rather than to the methods.

**Deep-learning methods produced physically invalid poses at a high rate.**
Distorted bond lengths, wrong stereochemistry, non-planar aromatic rings, atoms
overlapping. Classical docking cannot produce these because it samples within a
valid conformer generator and scores against a steric term; a learned generative
model has no such constraint. Note that this includes DiffDock, whose torsional
parameterisation guarantees clean *internal* geometry and guarantees nothing
about the ligand's relationship to the protein — most of the checks it fails are
intermolecular. This is module 7's frame-versus-all-atom trade appearing in a
different setting, with the same consequence.

**Why PDBBind was misleading.** Its test split does not control for similarity
between test and training complexes. Many test cases have a close analogue in
training — same protein family, similar ligand chemotype, similar pose. A model
that memorises "this pocket type binds this chemotype in this orientation" scores
well without generalising. This is exactly module 8's homology leakage, and its
effect here is larger than in protein structure prediction because binding sites
are even more conserved than folds.

The lasting change: **"RMSD $\le 2$ Å and PoseBusters-valid" became the reporting
standard**, and post-cutoff evaluation with explicit similarity filtering became
expected. AlphaFold3 reports on PoseBusters for this reason.

## Cofolding, and the remaining question

AF3-class models (module 7) predict protein and ligand coordinates jointly from
sequence and chemical structure. Conceptually this is right: it does not assume a
rigid receptor, it does not require knowing the pocket, and it handles induced
fit naturally because the whole complex is generated together.

Reported results beat classical docking on PoseBusters. Two qualifications
belong in any summary.

**The chemistry problem persists in a milder form.** All-atom generative decoders
can produce invalid geometry, which is why validity checks are reported alongside
accuracy rather than assumed.

**Leakage is harder to rule out than it looks.** Even a post-cutoff complex is
usually a known protein family with a known chemotype. The right control is
similarity filtering on the *binding site* and on the *ligand*, not on the whole
protein — and reporting accuracy stratified by that similarity, as module 8
argued.

## What the industry actually needs

Pose prediction is not the bottleneck. Three distinct tasks, in increasing order
of value and difficulty:

**1. Pose prediction.** Where does this ligand sit? Useful for medicinal
chemistry — understanding a structure–activity relationship, designing the next
analogue.

**2. Affinity prediction.** How tightly does it bind? This is what determines
whether a compound is worth making. The physics-based gold standard is **free
energy perturbation** — alchemically transforming one ligand into another in
simulation and computing the free energy difference — which reaches roughly
1–1.5 kcal/mol on congeneric series (large validation sets report RMSE in the
0.9–1.4 kcal/mol range; "about 1 kcal/mol" is the figure usually quoted and sits
at the optimistic edge) at a cost of GPU-hours to GPU-days per compound pair.
By the derivation above, even the optimistic end of that is a factor of five in
$K_D$ — which tells you how modest the gold standard is, and therefore how much
room a cheap method has.

Learned methods are far cheaper and, so far, less reliable outside their
training distribution. Boltz-2's addition of affinity prediction alongside
structure is the notable recent move in this direction: it reports accuracy
approaching FEP on the FEP+ benchmark at over a thousand times lower cost, and
won the CASP16 affinity track out of the box. The hedged reading as of late 2026
is that independent evaluation finds it works well as a binary active/inactive
classifier and shows limited precision at quantitative affinity *ranking* —
which is exactly the distinction this section is built around, arriving from a
new direction.

**3. Virtual screening.** Given $10^6$–$10^9$ compounds, which few thousand should
be tested? This needs only *ranking*, not accurate absolute affinity, and it needs
it at a per-compound cost low enough to be feasible. It is the task with the most
commercial value and the least reliable evaluation, because screening benchmarks
have their own pathologies. DUD-E and its relatives match decoys to actives on
physicochemical properties — molecular weight, logP, charge — precisely so those
cannot carry signal, but then choose decoys that are *topologically dissimilar*
to the actives. That leaves a different giveaway: the actives share scaffolds
with each other and the decoys do not, so a model can score well by recognising
a chemotype while learning nothing about binding.

**Pitfall:** Models trained on these sets have been shown to retain much of
their performance **with the protein masked out entirely**. That is the strongest
diagnostic available in this area and it is cheap to run: if a
structure-based screening model scores nearly as well without the structure, the
structure was not what it was using. Ask for that ablation whenever a paper
claims a structure-based screening result.

**Key idea:** Success at pose prediction implies very little about affinity
prediction or screening. The three tasks need different things — pose needs
steric complementarity, affinity needs the system-dependent terms that cancel in
pose ranking, screening needs only ranking but at a cost per compound six orders
of magnitude lower. A model that places ligands beautifully may rank them
terribly, and most of the field's headline results are about pose.

## How to read a claim in this area

A checklist, most of which generalises:

1. **Which task?** Pose, affinity, or screening. Do not let a pose result be read
   as an affinity result.
2. **Which docking regime?** Re-docking numbers are not cross-docking numbers.
3. **Is validity reported alongside accuracy?** Accuracy without validity is
   incomplete for any generative method.
4. **What controls similarity to training?** Whole-protein sequence identity is
   not enough; binding site and ligand similarity are what matter.
5. **Is accuracy stratified by that similarity?** The stratified curve is worth
   more than the average.
6. **What baseline, with what budget?** Vina is a strong baseline and was
   under-used until 2024.
7. **Is the pocket given?** Blind docking and site-directed docking are very
   different tasks.

## Recap

- Docking is sampling plus scoring; pose prediction works reasonably and affinity
  correlation is weak.
- Re-docking, cross-docking and apo docking differ by tens of points of success
  rate, and benchmarks usually report the easiest.
- DiffDock modelled the pose manifold — translations, rotations, torsions — and
  reported large gains on PDBBind.
- PoseBusters showed that on a genuinely held-out set those gains largely
  disappeared against classical docking — Vina 58% and GOLD 55% RMSD-and-valid
  against DiffDock's 12% — and that generative methods produced physically
  invalid poses at high rates. Validity checks became standard.
- PDBBind leakage was the cause, and binding-site conservation makes this leakage
  worse than the protein-fold equivalent.
- Pose prediction, affinity prediction and virtual screening are different tasks
  with different requirements, and success at the first implies little about the
  others.

Next: the last module of the seminar, on systems that attempt to do the research
itself.
