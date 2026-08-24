## Superposition, with the geometry

The claim that you can pack many features into few dimensions rests on a fact
about high-dimensional geometry that is worth making concrete.

In $\mathbb{R}^d$ you can have at most $d$ mutually orthogonal vectors. But by the
Johnson–Lindenstrauss lemma and related results, you can have **exponentially
many** vectors that are pairwise *nearly* orthogonal — with pairwise cosine
similarity below $\epsilon$, the number of such directions grows roughly as
$\exp(c\,\epsilon^2 d)$.

So a model can assign a direction to each of tens of thousands of features in a
few hundred to a few thousand dimensions, accepting small interference between
them. Interference is
tolerable exactly when features are **sparse**: if only 30 of 50,000 features are
active for a given residue, the expected cross-talk from the inactive ones is
small.

The consequences for interpretation:

- A feature's direction is generally not aligned with any coordinate axis, so
  neuron-level analysis finds mixtures.
- Reading out a feature requires knowing its direction, which is what the SAE
  decoder columns estimate.
- The number of recoverable features depends on how sparse the true feature code
  is, which is not known in advance and is effectively chosen by the $\ell_1$
  weight.

Elhage et al.'s toy models paper shows this behaviour arising cleanly in small
synthetic settings — as the number of features exceeds the dimension, the model
transitions from one-feature-per-dimension to superposed representations, with
the transition governed by feature sparsity and importance. It is the best
available evidence that superposition is a real phenomenon rather than an
interpretive convenience.

## SAE variants and why they exist

The plain $\ell_1$ formulation has known problems, and several variants address
them. Worth knowing because papers now use them without much explanation.

**Shrinkage.** The $\ell_1$ penalty biases active features toward smaller
magnitudes, since the penalty applies to the value not just the count. This
systematically underestimates feature activations and hurts reconstruction.

**Gated SAEs** separate the decision of *whether* a feature is active from *how
active* it is, applying the sparsity penalty only to the gate, which removes
shrinkage from the magnitude path.

**TopK SAEs** replace the $\ell_1$ penalty entirely by keeping only the $k$
largest activations and zeroing the rest. This makes $\ell_0$ an explicit
hyperparameter rather than something tuned indirectly through $\lambda$, which
simplifies comparison across runs.

**JumpReLU** uses a shifted threshold activation with a straight-through gradient
estimator, again decoupling the sparsity level from the magnitude penalty.

For reading a paper, the practical point is that **the reconstruction–sparsity
curve is the comparable quantity**, not the raw feature count, and variants
should be compared on that curve at matched $\ell_0$.

## Feature splitting

The phenomenon most likely to mislead when counting features.

Train an SAE with an expansion factor of 8 and you might find a feature for
"metal-binding site". Train one with an expansion factor of 32 on the same
activations and that feature may fracture into several: zinc-binding, iron-sulfur
cluster, calcium-binding, and so on.

Is that better? It depends on what the model actually represents. If ESM-2 has a
single unified metal-binding feature, the wider dictionary is splitting one true
feature into correlated fragments and the extra "features" are artefacts. If the
model distinguishes metal types, the narrow dictionary was merging distinct
features and the wider one is right.

There is no way to settle this from the SAE alone, which is why:

- Feature counts are only meaningful with the expansion factor stated.
- Comparisons between papers using different expansion factors are not
  comparisons.
- Hierarchical or multi-scale analyses — looking at how features split as the
  dictionary widens — are more informative than any single dictionary.

## Evaluating with F1 against annotations

The matching procedure needs care to interpret.

For a feature $f$ and annotation $a$, treat the feature activation as a score and
sweep a threshold, computing precision and recall against the residues carrying
that annotation. Report the best F1.

Three sources of optimism in this number:

1. **Threshold selection.** Taking the best F1 over thresholds is fitting one
   parameter per (feature, annotation) pair on the evaluation data. With tens of
   thousands of features and hundreds of annotations, some pairs will match well
   by chance.
2. **Multiple comparisons.** Searching all feature–annotation pairs for high F1
   is a large search. A null distribution — the F1 achievable by random directions
   in the same activation space — is the right control, and it should be reported.
3. **Annotation correlation.** Swiss-Prot annotations correlate with each other
   and with simple sequence properties. A feature matching "signal peptide" may be
   detecting N-terminal hydrophobicity, which is most of what a signal peptide is.

The strongest version of this evaluation holds out proteins, sets thresholds on a
training split, and reports a random-direction baseline. Whether a given paper
does all three is worth checking.

## Interpretability in this field versus in language models

Some differences that make protein interpretability easier and some that make it
harder.

**Easier:**
- **There is a ground-truth annotation database.** Swiss-Prot provides curated,
  residue-level labels. Nothing comparable exists for natural language semantics.
- **Features can be validated experimentally.** A hypothesis about a binding site
  is testable in a laboratory, which is a standard of evidence unavailable for
  "this feature detects deception".
- **The domain has structure to check against.** A feature claimed to detect a
  fold can be checked against PDB structures.

**Harder:**
- **Human intuition is weak.** A researcher reading a sentence knows immediately
  what it means. Reading a protein sequence, they know almost nothing, so manual
  feature inspection is far less effective.
- **Annotation coverage is genuinely incomplete.** Most of UniProt is
  unannotated, and Swiss-Prot itself is biased toward well-studied organisms and
  proteins — the same selection bias as the PDB, module 3.
- **The interesting features may be exactly the unannotated ones.** If the model
  has learned biology we do not know, we have no way to recognise it.

That last asymmetry is the reason this area is worth watching. The pitch for
protein interpretability is not model transparency for its own sake — it is that
a model trained on all of protein sequence space might contain regularities
nobody has catalogued, and sparse autoencoders are the first tool that makes
looking for them tractable. Whether that pays off is genuinely undecided, and it
is one of the better final-project directions in this track.
