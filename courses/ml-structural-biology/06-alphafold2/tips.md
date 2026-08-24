# Study guide

## Reconstruct the block from memory

Draw one Evoformer block with both tensors and all arrows between them. You need
exactly four couplings: pair → MSA (row attention bias), MSA → pair (outer
product mean), pair → pair (triangle operations), MSA → MSA (column attention).
If you can name what would break with each one deleted, you understand the
architecture at seminar depth.

Then draw the structure module: frames initialised at the origin, 8 shared-weight
IPA iterations, torsion prediction for side chains, FAPE on the output. Mark
where recycling re-enters.

## Retrieval prompts

- What are the shapes of the MSA and pair representations, and what does each
  index mean?
- Why is the outer product mean the natural generalisation of DCA's covariance?
- What constraint do triangle updates encode, and what does the operation cost?
- Give the three terms in the IPA attention logit and say which one provides
  geometric invariance.
- Write FAPE and name its four useful properties.
- Why is gradient taken only through the last recycling pass?
- What is the difference between pLDDT and PAE, and which one tells you whether
  two domains are correctly arranged?

## Common traps

- **Treating pLDDT as a probability of correctness.** It is a predicted lDDT
  value, calibrated on AlphaFold2's own errors, and it says nothing about
  relative domain placement.
- **Reading high confidence on a designed sequence as validation.** AF2's
  confidence on de novo sequences is exactly what hallucination methods optimise
  against, so it is a target, not an independent check.
- **Citing a single-sequence ablation that does not exist.** Figure 4a's
  MSA-related bar is *No raw MSA*, which substitutes pairwise frequency features
  — the paper calls the drop real but "not catastrophic". The largest bar is
  removing IPA and recycling together.
- **Thinking the structure module predicts coordinates.** It predicts frames;
  coordinates follow from frames plus ideal geometry plus side-chain torsions.
- **Forgetting the $L^3$ term.** Cubic scaling in the triangle operations is the
  reason long sequences are hard, and it is what every AF-class engineering
  effort targets.
- **Believing FAPE alone enforces valid chemistry.** Separate violation losses
  handle clashes and bond geometry.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Evoformer blocks | 48 |
| Structure module iterations | 8, shared weights |
| Recycling iterations | 3 (so 4 trunk passes) |
| $c_m$, $c_z$ | 256, 128 |
| MSA working set | up to 512 clustered sequences |
| FAPE clamp | 10 Å |
| Self-distillation set | ~350,000 predicted structures |
| CASP14 median GDT_TS | ~92; summed z-score 244.0 vs 90.8 for the next group |
| MSA masked-prediction loss weight | 2.0, the largest term |

## Productive extension

Run the MSA subsampling experiment described in the theory notes on a
transporter or a kinase with known open and closed states — reduce the MSA to 16
sequences, sample 50 seeds, and cluster the outputs. You will see the ensemble
behaviour that motivates modules 13 and 20. Then ask the question those modules
ask: is this a distribution over conformations, or an artefact of throwing away
data? The honest answer determines whether MSA subsampling is a method or a
symptom.
