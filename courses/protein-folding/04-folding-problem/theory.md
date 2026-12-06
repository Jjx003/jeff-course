## The metrics, briefly

Module 19 derives these properly and makes you implement them. This is enough to
read a CASP table.

**GDT_TS** (Global Distance Test, Total Score) — after optimal superposition, the
average of the percentages of residues whose alpha carbons fall within 1, 2, 4 and
8 Å of the truth. Range 0–100.

$$\text{GDT\_TS} = \frac{1}{4}\sum_{c \in \{1, 2, 4, 8\}} \%(\text{C}\alpha \text{ within } c\ \text{Å})$$

**TM-score** — a length-normalised similarity, range 0–1. Below 0.17 is what two
random structures score; 0.5 or above conventionally means "the same fold".

$$
\text{TM-score} = \max_{\text{align}} \left[ \frac{1}{L_{\text{ref}}}
\sum_{i \in \text{aligned}} \frac{1}{1 + (d_i / d_0)^2} \right]
$$

with $d_0$ a length-dependent scale factor. That factor is the entire reason the
metric exists, and module 19 has the figure.

**lDDT** (local Distance Difference Test) — a *local* score needing no
superposition at all: it compares pairwise distances within a neighbourhood.
Robust to domain motion, which turns out to matter enormously. Range 0–100.

**pLDDT** — the model's *predicted* lDDT, emitted per residue by AlphaFold2 and
ESMFold as a confidence estimate. Module 19 uses it.

## Co-evolution: the idea AlphaFold2 industrialised

The conceptual ancestor of the Evoformer is **co-evolutionary analysis**, and it
is worth understanding properly because AlphaFold2 is best read as a learned
version of it.

**Intuition:** two residues in physical contact constrain each other. A
destabilising mutation at one position is often rescued by a compensating mutation
at the other, so over evolutionary time the two alignment columns become
statistically dependent. Find the dependent column pairs and you have found the
contacts.

The catch — and the reason this took twenty years to work — is that raw column
correlations are dominated by *indirect* effects. If A touches B and B touches C,
then A and C will appear correlated even though they are nowhere near each other
in space. Transitivity swamps the signal.

The methods that worked all fit a **global** statistical model to the alignment
and read off the direct couplings:

- **Direct Coupling Analysis (DCA)** fits a Potts model — a pairwise
  exponential-family distribution over alignment columns — and takes the coupling
  matrix as the contact prediction.
- **PSICOV** does the same with a sparse-precision-matrix regulariser.
- **GREMLIN** uses an $L_1$-regularised pseudo-likelihood fit.
- **EVfold** wires the predicted contacts into a folding routine as restraints.

These genuinely folded small proteins from sequence alone in the early 2010s. Their
limitation was data: they need *thousands* of homologues to fit the couplings, which
rules out most novel proteins and most designed ones.

**Key idea:** AlphaFold2 keeps the Potts-model perspective and throws away the
hand-specified statistical model. The Evoformer does the same job as DCA — turn
alignment statistics into pairwise geometry — with a learned, end-to-end-trained
architecture. The jump came partly from MSAs, which were already a known trick, and
partly from finally having the right architecture to consume them.

## RoseTTAFold and the open-source response

In 2021 the **Baker lab** released **RoseTTAFold**: architecturally similar in
spirit — a three-track network carrying sequence, MSA and 2-D distance
representations — smaller, somewhat less accurate, and open from day one. That
last part mattered more than the accuracy gap. It is the reason there was an
open-source protein ML ecosystem at all in 2021–22, and the lineage runs directly
to RFdiffusion and everything in module 24.

## The bias in every training set

Every ML structure predictor is trained on the PDB, and the PDB is a biased sample
of protein space:

- Toward proteins that **crystallise well** — rigid, soluble, globular.
- Toward **single domains**, because whole multi-domain proteins often will not
  crystallise.
- Toward the **medically and industrially interesting** — disease targets,
  well-studied enzymes.
- Away from **disordered**, **membrane-embedded** and **transient-complex**
  proteins.

**Pitfall:** models are most reliable exactly where the data is thickest, and the
confidence score does not fully compensate. A confident-looking prediction for a
membrane protein or a transient complex deserves more scepticism than the same
score on a soluble enzyme. Membrane proteins in particular remain
under-represented; AlphaFold2 nonetheless does reasonably on many of them, which
is a happier outcome than the data distribution would predict.

## "Solved" — with six asterisks

The shorthand is useful and the press release was an oversimplification. Still
open:

- **Conformational change.** You get one static structure. Real proteins move, and
  for many of them the motion *is* the function.
- **Disorder.** AlphaFold2 honestly reports low confidence and gives you nothing
  usable in its place — no ensemble, no distribution.
- **Assemblies and stoichiometry.** AlphaFold-Multimer and AlphaFold3 improved
  this substantially and did not close it; CASP16's assessors called complex
  prediction "an unsolved challenge".
- **Small molecules.** AlphaFold3 and the open co-folding models made this a real
  capability, and module 24 covers the serious caveat that came with it.
- **Design.** Given a target shape, produce a sequence that folds into it. This is
  a different problem, and it is what ProteinMPNN, RFdiffusion and ESM3 are for.
- **Function.** Knowing the shape does not tell you what the protein does. This is
  where multimodal models start to earn their keep.

**Key idea:** the folding problem is solved enough that "what shape is this
protein?" is no longer the central question of computational biology. The central
questions now are dynamics, design and function — which is exactly the shape of
the second half of this course.

## What each part of the course assumes from here

- Modules 5–8: **Biopython**, the lingua franca of computational biology since
  long before any of this.
- Modules 9–14: **ESM-2 and ESM3** — the language models that replaced alignments.
- Modules 15–17: AlphaFold2's internals, and ESMFold's argument against them.
- Modules 20–24: **design and lead optimisation** — what happens after prediction.
