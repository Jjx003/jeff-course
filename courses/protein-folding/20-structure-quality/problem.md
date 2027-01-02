You now have a predicted structure. How good is it? The honest answer is that
"good" is four different questions with four different answers, and choosing
the wrong one is how people end up rejecting correct predictions and shipping
broken ones.

The four questions:

1. How far apart are the atoms overall, after the best possible fit? (RMSD)
2. Is it the same overall fold, in a way that lets you compare proteins of
   different sizes? (TM-score)
3. Is the local neighbourhood of each residue right? (lDDT, defined in
   *ESMFold: replacing the MSA with a language model*)
4. Where does the model *think* it is right? (pLDDT)

The first three need a reference structure to compare against. The fourth
does not: it is the model's own estimate of question 3. At prediction time
you usually have no reference, so pLDDT is all you get, and it is a
**confidence, not a measured coordinate error**. This module computes 1, a
simplified 2, and reads 4. lDDT itself is not computed here.

## What to build

Three short tasks, all on toy embedded PDB structures so the output
is fully deterministic:

1. **RMSD** between two pre-aligned 5-residue structures (a "true"
   reference and a "predicted" model).
2. A simple **TM-score-like** metric on the same pair.
3. **pLDDT distribution analysis** on a third structure that has
   pLDDT values stored in the B-factor column (AlphaFold / ESMFold
   convention).

## Why these three metrics?

- **RMSD (Root Mean Squared Deviation)** is the most common
  pairwise structural-similarity metric. Easy to compute, but its
  units (Ångströms) and unboundedness make it hard to interpret
  across proteins of different sizes.
- **TM-score** is the standard "size-normalised" similarity metric.
  Bounded in $[0, 1]$ where higher is more similar. We compute a
  simplified version with a fixed $d_0$.
- **pLDDT** is the AlphaFold / ESMFold per-residue confidence score,
  stored in the B-factor column of the predicted PDB. Reading the
  distribution is essential for interpreting any predicted structure.

## Input — three embedded PDBs

The starter file embeds three short PDB strings.

### TRUE structure (a 5-residue alpha-trace)

```text
R1 at (0.0, 0.0, 0.0)
R2 at (3.8, 0.0, 0.0)
R3 at (7.6, 0.0, 0.0)
R4 at (11.4, 0.0, 0.0)
R5 at (15.2, 0.0, 0.0)
```

Five residues in a perfectly straight line along $x$, 3.8 Å apart.

### PREDICTED structure (slightly off in $z$)

```text
R1 at (0.0, 0.0, 0.0)        (perfect)
R2 at (3.8, 0.0, 0.0)        (perfect)
R3 at (7.6, 0.0, +1.0)       (1 A above)
R4 at (11.4, 0.0, -1.0)      (1 A below)
R5 at (15.2, 0.0, 0.0)       (perfect)
```

A symmetric "kink" in the middle that doesn't affect the endpoints.

### pLDDT structure (5 residues, AlphaFold-style)

A separate PDB whose ATOM lines have pLDDT in the B-factor column:

```text
R1: pLDDT 88.0
R2: pLDDT 75.0
R3: pLDDT 62.0
R4: pLDDT 92.0
R5: pLDDT 81.0
```

The coordinates of this structure are irrelevant for the analysis;
we only read the B-factors. It is also a *different* toy from the
TRUE/PREDICTED pair, so do not read R3's low pLDDT here as an explanation of
R3's 1 Å error above. The example deliberately keeps the two ideas separate:
the error needs a reference, the confidence does not.

![Protein contact map, PDB ID 2QIP chain A](https://commons.wikimedia.org/wiki/Special:Redirect/file/Protein_Contact_Map%2C_2-Color%2C_2QIP-A.png)

*A contact map reduces a 3D protein structure to residue pairs that are close
in space. Image from Wikimedia Commons, Chuck.sweet, public domain.*

## RMSD formula

For $N$ atom pairs $(p_i, q_i)$ assumed to be already optimally
aligned:

$$\text{RMSD} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \lVert p_i - q_i \rVert^2}$$

Read it inside out: **D**eviation per atom, **S**quare it, take the
**M**ean, then the square **R**oot. By hand, for our two structures:

| Residue | True | Predicted | Difference | Distance | Squared |
|---|---|---|---|---|---|
| R1 | (0, 0, 0) | (0, 0, 0) | (0, 0, 0) | 0 | 0 |
| R2 | (3.8, 0, 0) | (3.8, 0, 0) | (0, 0, 0) | 0 | 0 |
| R3 | (7.6, 0, 0) | (7.6, 0, +1) | (0, 0, +1) | 1 | 1 |
| R4 | (11.4, 0, 0) | (11.4, 0, −1) | (0, 0, −1) | 1 | 1 |
| R5 | (15.2, 0, 0) | (15.2, 0, 0) | (0, 0, 0) | 0 | 0 |

Sum of squares $= 2$, mean $= 2/5 = 0.4$, and
$\text{RMSD} = \sqrt{0.4} \approx 0.6325$ Å.

Squaring before averaging makes large misses count more. One residue off by
2 Å adds 4 to the sum, as much as four residues off by 1 Å each.

### Why real RMSD needs a fit first, and why this toy skips it

RMSD compares atoms at fixed coordinates, so it only makes sense once the two
structures are placed on top of each other as well as possible. Moving a
structure *rigidly* (sliding it, turning it, never bending or reflecting it)
does not change its shape, so the fit is allowed to do exactly that.

- **Sliding (translation).** Toy in 1-D: true points at 0 and 2, predicted
  points at 1 and 3. Compared as they stand, every point is off by 1, so
  RMSD = 1. But it is the same shape, moved. Subtract each set's centroid
  (1 and 2) and both become $-1, +1$, so RMSD = 0.
- **Turning (rotation).** Toy in 2-D: true $(-1, 0), (1, 0)$, predicted
  $(0, -1), (0, 1)$. Both are centred already. As they stand, each point is
  $\sqrt 2$ away. Turn the prediction 90° and it matches exactly. The
  **Kabsch algorithm** finds the best rotation for any number of points in
  one step.

Our TRUE and PREDICTED toys already share a centroid: both are at
$(7.6, 0, 0)$, because the +1 and −1 shifts cancel. So no sliding is needed.
A full Kabsch fit *would* still tilt the prediction by about 1.5°, trading a
little error at the ends for less at R4, and would lower the RMSD slightly to
about 0.62 Å. The exercise leaves that rotation out on purpose, so the number
you print, 0.6325 Å, is the **unfitted** RMSD. The lesson: an RMSD is only
as good as the fit before it, and a report should say whether one was done.
Theory.md walks through what Kabsch does.

## TM-score-like formula

A simplified version of the standard TM-score:

$$\text{TM-like}(d_0) = \frac{1}{L} \sum_{i=1}^{L} \frac{1}{1 + (d_i / d_0)^2}$$

with $d_i$ the per-residue distance (after alignment) and $d_0$ a
length-normalisation parameter. The real TM-score uses
$d_0(L) = 1.24 \cdot (L - 15)^{1/3} - 1.8$ for $L > 15$, which is
ill-defined for our 5-residue toy. We use a **fixed $d_0 = 2.0$ Å**
for simplicity.

Each residue contributes a score between 0 and 1 that falls off with its
distance: $d = 0$ gives 1, $d = d_0$ gives $1/(1+1) = 0.5$, and $d = 2d_0$
gives $1/(1+4) = 0.2$. So $d_0$ is the distance at which a residue earns half
credit. A residue 20 Å away earns almost nothing instead of dominating, as it
would in RMSD, where it would add 400 to the sum of squares. This is why
TM-score describes the overall fold better than RMSD when a loop flops.

For our pair with distances $[0, 0, 1, 1, 0]$:

$$\text{TM-like}(2.0) = \frac{1}{5}\!\left[1 + 1 + \frac{1}{1.25} + \frac{1}{1.25} + 1\right] = \frac{4.6}{5} = 0.92$$

## pLDDT analysis

Walk the third PDB's ATOM lines, extract the B-factor of each unique
residue, and compute:

- Mean, min, max.
- Fraction with pLDDT > 70 (the "confident" threshold).
- Fraction with pLDDT > 90 (the "very high confidence" threshold).

For our values $[88, 75, 62, 92, 81]$:

- Mean: $79.6$
- Min / max: $62.0 / 92.0$
- Fraction $> 70$: $4/5 = 0.80$
- Fraction $> 90$: $1/5 = 0.20$

## Required output (exact)

```text
RMSD computation
  Atoms compared: 5
  Per-residue distances (A): [0.000, 0.000, 1.000, 1.000, 0.000]
  RMSD: 0.6325 A

TM-score-like metric (d_0 = 2.000)
  Score: 0.9200

pLDDT analysis
  Residues: 5
  Mean pLDDT: 79.60
  Min pLDDT:  62.00
  Max pLDDT:  92.00
  Fraction with pLDDT > 70: 0.80 (4/5)
  Fraction with pLDDT > 90: 0.20 (1/5)
```

## What you should learn

- **RMSD is a one-line formula** but interpretation needs care:
  units are Å, magnitude depends on protein size, and small RMSD
  can hide locally bad regions (think a single rigid body with one
  flapping loop).
- **TM-score is bounded** in $[0, 1]$ and roughly comparable across
  proteins. > 0.5 means "same fold" by the original Zhang/Skolnick
  definition; > 0.8 means "very similar". The full formula uses a
  $d_0$ that scales with protein length; ours is a fixed-$d_0$
  simplification.
- **pLDDT is per-residue and lives in the B-factor column** in
  AlphaFold / ESMFold predictions. Mean pLDDT > 70 is "good"; > 90
  is "very high confidence"; below 50 means the model is uncertain
  and you shouldn't trust the local geometry. These bands describe
  confidence. They are not Ångström errors, and only a comparison with a
  reference (RMSD, TM-score, lDDT) measures error.
- **The B-factor column reuse** is non-standard from a
  crystallographer's perspective — be aware when you mix predicted
  and experimental structures in the same downstream pipeline.
