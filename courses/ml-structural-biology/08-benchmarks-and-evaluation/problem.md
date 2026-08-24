# What the numbers mean

Every paper in this track reports a number. Reading those numbers correctly is
most of what separates a useful seminar discussion from an exchange of press
releases. This module covers the metrics, the benchmark that made the field
honest, and the leakage problem that no benchmark has fully solved.

![Comparison of RMSD, GDT_TS, TM-score, and lDDT showing how each responds to a single badly placed domain versus distributed small errors](/courses/ml-structural-biology/08-metrics.svg)

*The same two predictions score very differently depending on the metric.
Superposition-based metrics are dominated by the worst region; lDDT is not.*

## Learning objectives

By the end of this module you should be able to:

- define RMSD, GDT_TS, TM-score, lDDT and DockQ and state what each is blind to;
- explain why TM-score needs a length-dependent normalisation and RMSD does not
  have one;
- explain what makes CASP a strong evaluation and what it still cannot control;
- describe how homology leaks across a temporal split;
- state the specific evaluation question to ask of any structure paper.

## RMSD, and why it is not enough

Root-mean-square deviation, after optimal superposition:

$$\mathrm{RMSD} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \| \mathbf{x}_i - \hat{\mathbf{x}}_i \|^2}$$

It is the obvious metric and it has two disqualifying problems for structure
prediction.

**It is dominated by the worst region.** Squaring means one domain misplaced by
20 Å contributes more than a hundred residues misplaced by 2 Å. A prediction
where every domain is essentially perfect but the hinge angle between them is
wrong scores terribly, even though it is far more useful than a prediction that
is uniformly mediocre.

**It has no meaningful scale across lengths.** An RMSD of 5 Å is a disaster for a
50-residue protein and a decent result for a 500-residue one. There is no
threshold you can quote that means the same thing at different sizes.

Both problems trace to the same source: RMSD is a single global average of a
quantity whose meaning is local.

## GDT_TS

The Global Distance Test, CASP's traditional headline metric. Superimpose model
on reference (searching over superpositions to maximise the score), then count
what fraction of residues fall within each of four distance cutoffs and average:

$$\mathrm{GDT\_TS} = \frac{P_1 + P_2 + P_4 + P_8}{4}$$

where $P_d$ is the percentage of $C_\alpha$ atoms within $d$ Å of their reference
position. GDT_HA is the high-accuracy variant using 0.5, 1, 2 and 4 Å.

Because it counts residues under thresholds instead of averaging squared
distances, a small badly-wrong region cannot dominate. Rough interpretation:

| GDT_TS | Meaning |
|---|---|
| $> 90$ | Comparable to experimental agreement between independent determinations |
| 70–90 | Correct fold, good detail |
| 50–70 | Correct fold, substantial errors |
| 30–50 | Roughly correct topology |
| $< 20$ | Essentially unrelated |

AlphaFold2's CASP14 median of about 92 sits in the top row, which is the precise
sense in which the problem was declared solved.

## TM-score

The template-modelling score fixes the length problem explicitly:

$$\mathrm{TM\text{-}score} = \frac{1}{L_{\text{target}}}\sum_{i=1}^{L_{\text{aligned}}} \frac{1}{1 + (d_i/d_0)^2}, \qquad d_0 = 1.24\sqrt[3]{L_{\text{target}} - 15} - 1.8$$

Each aligned residue contributes a value between 0 and 1 that decays smoothly
with its deviation $d_i$, and the decay scale $d_0$ grows with protein length.
That normalisation is the whole point: it makes the score comparable across
sizes, so a fixed threshold means the same thing everywhere.

The threshold everyone uses: **TM-score $> 0.5$ implies the same fold**, and
below about 0.17 the score is what random unrelated structures produce. TM-score
is therefore the right metric for "did we get the topology right" and the wrong
metric for fine accuracy.

Note it is asymmetric — normalising by the target's length means
TM-score(A,B) $\neq$ TM-score(B,A). Papers should say which normalisation they
used and often do not.

![Two plots: the decay scale d-zero against chain length, rising from about 2 Å at fifty residues to about 10 Å at a thousand; and the per-residue contribution curve against deviation for four chain lengths, showing the same deviation counting for much more in a short chain](/courses/ml-structural-biology/08-tm-score-normalisation.svg)

*What the normalisation actually does. A 5 Å deviation contributes about 0.17 in
a 50-residue chain and about 0.81 in a 1000-residue one. Computed from the
formula above; regenerate with
`uv run tools/course-figures/ml_structural_biology_figures.py`.*

## lDDT

The local distance difference test, and the metric most worth understanding
because AlphaFold2's confidence head predicts it.

lDDT is **superposition-free**. Instead of aligning the structures, it compares
*distances*:

1. In the reference structure, take all atom pairs closer than an inclusion
   radius $R_0 = 15$ Å (excluding pairs within the same residue).
2. For each such pair, compare the distance in the model to the distance in the
   reference.
3. Count the distance as preserved if it agrees within 0.5, 1, 2 or 4 Å.
4. lDDT is the average of the four preserved fractions, expressed as a
   percentage.

Because there is no superposition, a wrong domain arrangement does not corrupt
the score for correctly built domains — the local environments are still right.
This makes lDDT the natural metric for "is the local geometry correct", and it
composes to a per-residue score, which is what pLDDT predicts.

The trade is exactly the flip side: **lDDT is nearly blind to global
arrangement.** A protein with two perfect domains hinged wrongly can score above
90. So lDDT and TM-score are complementary, and reporting only one is a choice
that should be noticed.

That claim is easy to demonstrate rather than assert:

![Two plots from a simulation: RMSD and lDDT against the hinge rotation of a second domain, with RMSD rising steadily while lDDT declines slowly; and lDDT plotted directly against RMSD, showing lDDT still around 70 when RMSD has passed 4 Å](/courses/ml-structural-biology/08-lddt-vs-rmsd.svg)

*A simulated two-domain chain whose domains are never internally altered — only
their relative arrangement changes. RMSD rises without bound while lDDT decays
gently, because every local environment inside each domain is still correct.
Regenerate with `uv run tools/course-figures/ml_structural_biology_figures.py`.*

| Metric | Superposition | Sensitive to global error | Length-normalised |
|---|---|---|---|
| RMSD | Yes | Overly | No |
| GDT_TS | Yes | Yes | Partially |
| TM-score | Yes | Yes | Yes |
| lDDT | No | Barely | Yes |

## Interfaces: DockQ

For complexes, the question changes from "is the fold right" to "is the interface
right". **DockQ** combines three CAPRI quantities into one score in $[0,1]$:

- $f_{\text{nat}}$, the fraction of native residue–residue contacts recovered;
- iRMSD, the RMSD of interface residues after superposing on the interface;
- LRMSD, the ligand-chain RMSD after superposing on the receptor chain.

Conventional bands: $\ge 0.80$ high quality, $0.49$–$0.80$ medium,
$0.23$–$0.49$ acceptable, below that incorrect. Any paper reporting complex
prediction should give DockQ or the CAPRI classes; a global lDDT over a complex
can be high while the interface is entirely wrong, because most of the atoms are
in the individually correct chains.

## Chemical validity: PoseBusters

For small-molecule poses, accuracy is not enough — you also need the answer to
be a molecule. The **PoseBusters** suite checks a list of physical and chemical
conditions that never look at the reference *pose*: bond lengths and angles within
tolerance, planar aromatic rings, no internal clashes, an internal energy not far
above a relaxed conformer's, and no clashes with the protein, its cofactors or
retained crystallographic waters. One group of checks does compare against
something — the *input* molecule, verifying that the returned pose still has the
same formula and the same stereochemistry it was given. That is a different thing
from comparing against the answer, and it is what makes the suite usable
prospectively on a target with no known structure.

The standard reporting unit is therefore not "RMSD $\le 2$ Å" but "RMSD $\le 2$ Å
**and** PoseBusters-valid". The gap between those two numbers is often
substantial for generative models, which is exactly the failure mode module 7
predicted when the frame representation was dropped. Module 26 returns to it.

## CASP

The Critical Assessment of Structure Prediction, run every two years since 1994,
is the reason this field has a credible history rather than a series of
self-reported claims.

The design that makes it work:

- **Targets are genuinely blind.** Sequences of structures that have been solved
  but not yet released are given to predictors. Nobody, including the
  organisers' own groups, can have seen the answer.
- **A submission deadline measured in weeks.** No opportunity to iterate against
  the answer.
- **Independent assessors** choose metrics after submissions close, which
  prevents metric-shopping.
- **Categories by difficulty**, particularly free modelling (no usable template)
  versus template-based, so that progress on the hard cases is visible rather
  than averaged away.

What CASP still cannot control: target selection reflects what structural
biologists were solving that year, sample sizes per category are small (tens of
targets), and it evaluates a *system*, so a group's result mixes the model with
its MSA pipeline and its ranking heuristics.

This is the chart that a blind assessment makes possible, and no self-report
could:

![Bar chart of median backbone accuracy across CASP14 domains for the fifteen top-scoring CASP14 groups, with AlphaFold at just under 1 Å and every other group clustered between 2.8 and 3.3 Å](/courses/ml-structural-biology/af2-fig1a-casp14-accuracy.png)

*Jumper et al. 2021, Figure 1a (CC BY 4.0). Median Cα r.m.s.d.₉₅ over 87 CASP14
domains for the top-15 entries out of 146; lower is better, and the error bars
are 95% confidence intervals from 10,000 bootstrap samples. The gap between first
and second is larger than the gap between second and fifteenth — which is the
shape of a discontinuity rather than an increment.*

**CAMEO** complements CASP by evaluating continuously against each week's newly
released PDB entries, giving a much larger sample at the cost of blindness being
weaker.

## Leakage, and why temporal splits are not enough

Here is the problem that all of this still fails to solve.

The standard defence is a **temporal split**: train on structures deposited
before a cutoff, test on structures released after. This eliminates the crudest
leakage — the test structure was not in training.

It does not eliminate **homology leakage**. A protein deposited in 2024 may be
70% identical to one deposited in 2004. The model has seen the fold, the binding
site, and most of the local geometry. Predicting the new one is closer to
retrieval than to generalisation, and the reported accuracy is a mixture of the
two with the proportion unstated.

This is not a hypothetical concern:

- **Fold space is nearly saturated.** Genuinely novel topologies are rare, so
  most new structures resemble old ones by construction.
- **Ligand binding sites are extremely conserved.** For a cofolding model, a
  "new" complex is often a known pocket type with a known chemotype.
- **Sequence identity understates similarity.** Two proteins at 25% identity can
  share a fold. Structural similarity searches (TM-score against the training
  set) are the right filter, and they are more expensive so they are used less
  often.

The strongest available protections, in rough order of strength:

1. Blind prospective evaluation (CASP, or a wet-lab experiment).
2. Filtering the test set by *structural* similarity to training, not just
   sequence identity.
3. Reporting accuracy stratified by maximum similarity to the training set, so
   the reader can see the curve rather than a single average.
4. A plain temporal split.

Most papers do (4). The good ones do (3), and stratified curves are the single
most informative table in a structure-prediction paper.

## The question to ask of every paper

One question, applied every time:

> **On what distribution of targets is this number an average, and how similar
> are those targets to the training set?**

If the paper does not let you answer it, the number is not interpretable. That
is not always the authors' fault — the information is genuinely hard to compute
— but it changes the number from evidence into a claim.

A single headline accuracy figure hides how wide that spread can be inside one
model:

![Training curves of lDDT against optimiser step for one model, plotted separately for intraligand, intraprotein, intra-DNA, intra-RNA, protein–ligand, protein–protein, protein–DNA and protein–RNA evaluation subsets, with the curves plateauing between about 40 and 94](/courses/ml-structural-biology/af3-fig2d-training-curves.png)

*Abramson et al. 2024, Figure 2d (CC BY 4.0). The same weights, evaluated on
eight subsets, plateau anywhere from lDDT ≈ 40 to lDDT ≈ 94. Protein–RNA sits at
the bottom throughout. Any single "AlphaFold3 accuracy" number is an average over
a chosen mixture of these, and the mixture is a choice the evaluator makes.*

## Recap

- RMSD is dominated by the worst region and has no length-independent scale.
- GDT_TS counts residues under thresholds; TM-score normalises by a
  length-dependent $d_0$ and gives a fold-identity threshold at 0.5.
- lDDT is superposition-free and local, which makes it robust to domain
  misarrangement and blind to it — the complement of TM-score.
- DockQ scores interfaces; PoseBusters checks chemical validity for ligand poses,
  and the joint criterion is the honest one.
- CASP's blindness, deadlines and independent assessment made the field's history
  credible; CAMEO trades blindness for sample size.
- Temporal splits do not remove homology leakage. Stratifying results by
  similarity to training is the best routinely available fix.

Next: a drill to make this arithmetic automatic.
