**Recovery** asks how much of a reference answer was reproduced. **Self-consistency** asks whether a round trip brings you back to your starting point. Imagine translating a sentence into another language and back. Two translations can differ in wording yet return the same original sentence. Even a perfect round trip does not independently establish that either translation is good.

The replacement is a loop. Design a sequence for your backbone. Fold that
sequence with a structure predictor. Compare the refolded structure to the
backbone you started with. If they match, the design is *self-consistent*.

## What to build

Five TODOs, all of them in the evaluation machinery:

1. **Kabsch superposition** — optimal rotation, with the determinant
   correction that stops it returning a reflection.
2. **Per-residue deviations** after superposition.
3. **scRMSD, $d_0$, and an approximate TM-score** — the length scale now varies with chain length, unlike the fixed scale in module 20. A single rigid fit is still not the full TM-score search.
4. **Burial** — neighbour count per residue, which is all the designer needs.
5. **The designer** — burial- and helix-conditioned logits over the twenty
   amino acids.

The target backbone and the refolded ensemble are provided.

**Key idea:** self-consistency asks a different question from recovery. Recovery
asks "did you write the sequence evolution wrote?" — to which the right answer
is usually *no, and that's fine*. Self-consistency asks "does your sequence
encode the shape you asked for?", which is the thing you actually wanted.

## The target

A de novo three-helix bundle: three 14-residue helices joined by two 4-residue
loops, 50 residues total. The helices use ideal $\phi = -57°$, $\psi = -47°$;
the loop torsions were found by minimising the radius of gyration subject to a
no-clash penalty, which folds the three helices back against each other.

**Pitfall:** this backbone has no wild-type sequence. It was never in an
organism. That is not an artefact of the exercise — it is the normal situation
in de novo design, and it means **sequence recovery is not merely a weak metric
here, it is undefined**. There is nothing to recover. Self-consistency exists
partly because this case is so common.

## About the refolded ensemble

Running a real structure predictor needs a GPU and several minutes per
sequence, so this module does not. Instead it hands you an ensemble of
structures at **stipulated** accuracies: the target backbone with its torsions
perturbed by a known amount, from 0.5° to 8°.

**Pitfall:** those structures are not predictions. Nothing here infers a
structure from a sequence, and no result in this module says anything about
whether any particular design would fold. What the ensemble is *for* is the
metrics — it gives you a controlled sweep across the accuracy range so you can
find out where the two conventional pass marks actually sit. Every number in
parts 3, 4 and 5 is real; only the claim "a design produced this structure" is
withheld. The tips have the real ESMFold wiring.

## What the exercise is really asking

Two thresholds are in common use for self-consistency:

- **scRMSD < 2 Å**
- **scTM > 0.5**

They are quoted almost interchangeably in papers. Part 4 asks you to find out
whether they agree, by locating each threshold on the same accuracy sweep. Part
5 asks you to construct the case where they come apart: a **hinge error**, in
which one loop torsion is twisted so the last helix swings out while everything
before it stays exact. That is the realistic failure mode, and isotropic noise
cannot produce it.

## Expected output

```text
Part 1 - the target backbone
  Residues: 50 (3 helices of 14, 2 loops of 4)
  Radius of gyration: 9.15 A (globular reference for L=50: 9.73 A)
  Closest non-local CA pair: 4.99 A
  Long-range contacts (<8 A, |i-j| >= 6): 63
  Burial within 10 A: min 9, max 28, mean 16.6
  d0 for TM-score at this length: 2.26 A

Part 2 - designing for it
  Sequences sampled: 12 at temperature 0.45
  Modal sequence: ERRLLLELLLELLRRGGGRRLLERLLEELLRRGLGGLRLLLELLLELLRR
  Hydrophobic at the 12 most buried positions:  100%
  Hydrophobic at the 12 most exposed positions: 0%
  Mean pairwise identity among designs: 32%
  Mean agreement with the modal sequence: 45%
  ...

Part 3 - the refolded ensemble (accuracies stipulated, not predicted)
  torsion noise   scRMSD    scTM   <2A   >0.5
        0.5 deg     0.28   0.984   yes   yes
        ...
        8.0 deg     4.43   0.356    no    no

Part 4 - where the two pass marks actually sit
  scRMSD reaches 2.0 A at 3.52 deg of noise
  scTM reaches 0.50 at 5.36 deg of noise
  At scTM = 0.50 the scRMSD is 3.02 A
  ...

Part 5 - the failure mode they disagree about
  twist   scRMSD    scTM   <2A   >0.5
      5     0.47   0.960   yes   yes
      ...
     30     2.77   0.537    no   yes
```

The full expected output ships with the module and the grader checks against
it, so your numbers should match to three decimal places.

## Reading the result

**Answer: do the two thresholds agree?** No, and not by a little. On this
sweep scRMSD hits 2 Å at 3.52° of torsion noise while scTM hits 0.5 at 5.36°.
At the point where scTM says "just barely acceptable", the scRMSD is **3.02 Å**
— half again as loose as the RMSD criterion. A paper reporting designability
by scTM > 0.5 and one reporting it by scRMSD < 2 Å are not reporting the same
quantity, and at $L = 50$ the scTM criterion is substantially more permissive.

That correspondence is not universal. It depends on $d_0$, which depends on
length, and on the *shape* of the error — here, uniform torsion noise. Part 5
changes the shape and the relationship moves.

**Answer: what does the hinge case show?** At a 30° twist the model fails the
RMSD test (2.77 Å) and passes the TM test (0.537). Seven residues — 14 % of the
chain — sit more than 4 Å out and carry **48 %** of the mean square deviation.
RMSD averages squares, so those seven set the number. TM-score caps each
residue at one point, so those seven can cost at most 14 % of the score and the
43 residues inside 4 Å still count.

Which metric is right depends on what you asked for. If you wanted a rigid
scaffold, the hinge is a failure. If you wanted a fold, it is a success with a
floppy terminus. Quoting one number without saying which question you asked is
the actual error.

## What you should learn

- **Self-consistency replaced recovery** because recovery measures agreement
  with evolution rather than agreement with your design goal — and for de novo
  backbones it does not exist at all.
- **scRMSD < 2 Å and scTM > 0.5 are different tests.** Know which one a
  reported designability figure used.
- **RMSD is set by its worst residues; TM-score by its best.** The hinge case
  makes that quantitative.
- **Kabsch needs its determinant correction**, or a mirror image scores
  perfectly.
- **A pass rate describes this sample and scoring rule.** It is not an intrinsic property of a backbone.
- And the caveat that the next module cannot escape: self-consistency is
  **circular**. The Deep dive works through why.
