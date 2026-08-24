# Study guide

## Compute one lDDT by hand

Use the worked example in the theory notes, then invent your own: pick counts for
the four thresholds and compute the score. Do it until the structure of the
formula — four thresholds, averaged, no superposition — is automatic. You will
read pLDDT numbers for the rest of the track and they mean nothing if you cannot
reconstruct what is being predicted.

Then do the same for TM-score's $d_0$ at $L = 50$, $L = 150$ and $L = 500$. Notice
the range: roughly 2.3 Å to 7.9 Å. That spread is the entire reason the metric
exists.

## Retrieval prompts

- Why is RMSD dominated by the worst-placed region?
- What does GDT_TS average over, and what does GDT_HA change?
- Why does $d_0$ scale as $L^{1/3}$?
- What is the TM-score threshold for "same fold", and what is the random
  baseline?
- Describe lDDT's computation in four steps. What is it blind to?
- What three quantities does DockQ combine?
- Why is "RMSD $\le 2$ Å and PoseBusters-valid" the honest reporting unit for a
  ligand pose?
- Name two things a temporal split does not protect against.

## Common traps

- **Comparing lDDT across papers.** Definitions vary in details — all-atom versus
  $C_\alpha$, inclusion radius, whether stereochemistry checks are included.
- **Reading a high global lDDT on a complex as a correct interface.** Most atoms
  are in the individually correct chains; use DockQ.
- **Believing a post-cutoff test set is clean.** Ask about structural, not just
  sequence, similarity to training.
- **Treating small GDT differences in CASP as meaningful.** Tens of targets is a
  small sample; mid-table differences are frequently noise.
- **Quoting a design success rate without the funnel.** The denominator is the
  claim.
- **Forgetting metric saturation.** Above ~90, you are competing with the
  reference structure's own uncertainty.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| GDT_TS thresholds | 1, 2, 4, 8 Å (HA: 0.5, 1, 2, 4) |
| lDDT thresholds | 0.5, 1, 2, 4 Å; inclusion radius 15 Å |
| TM-score same-fold threshold | 0.5 |
| TM-score random baseline | ~0.17 |
| $d_0$ at $L = 150$ | ~4.6 Å |
| DockQ quality bands | 0.23 / 0.49 / 0.80 |
| AlphaFold2 CASP14 median GDT_TS | ~92 |
| CASP cadence | every two years since 1994 |

## Productive extension

Pick any structure-prediction or cofolding paper from the last two years and
write a one-page evaluation critique: what was the test distribution, what
similarity filtering was applied, was accuracy stratified, how many samples per
target, and what would you need to see to believe the headline claim. This is
exactly the exercise a seminar presentation should do, and it is more useful
practice than re-deriving the architecture.
