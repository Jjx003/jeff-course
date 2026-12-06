## The ESM family, in numbers

| Model | Parameters | Training data | Notable capability |
|---|---|---|---|
| ESM-1b | 650 M | UniRef50 | Representations that transfer; contact prediction from attention |
| ESM-1v | 650 M × 5 ensemble | UniRef90 | Zero-shot variant effect prediction |
| ESM-MSA-1b | 100 M | MSAs as input | Axial attention over alignments, a hybrid |
| ESM-2 | 8 M to 15 B | UniRef | Scaling series; backbone of ESMFold |
| ESM-3 | up to 98 B | Sequence, structure, function tokens | Multimodal generative model over all three |

Two things worth noting about this progression.

**ESM-MSA-1b is the hybrid that gets forgotten.** It takes an MSA as input and
uses axial attention — the same row/column pattern as the Evoformer — and it
outperformed single-sequence models of comparable size on contact prediction. Its
existence complicates the clean "scale replaces alignment" narrative: at fixed
compute, using the alignment explicitly was better.

**ESM-3 changes the object.** Rather than a sequence model, it is a generative
model over sequence, structure and function *tokens* jointly, trained with a
masked objective across all three modalities. You can condition on any subset and
generate the rest — specify a partial structure and a function annotation and
sample a sequence. This is the language-model lineage arriving at the same
capability as the design methods from modules 15–17, from the other direction.

## Reading contacts out of attention

Rao et al.'s result is worth understanding mechanically, since it is the clearest
evidence about what the model represents.

Take a trained model's attention maps: for each layer $\ell$ and head $h$, an
$L \times L$ matrix $A^{(\ell,h)}$. Fit a logistic regression from the stacked
attention values at position $(i,j)$ to the binary label "in contact", using a
small number of proteins with known structures:

$$p(\text{contact}_{ij}) = \sigma\!\left(\sum_{\ell,h} w_{\ell h}\, A^{(\ell,h)}_{ij} + b\right)$$

with symmetrisation and an average-product correction — the same correction from
module 5's DCA machinery, applied to attention instead of couplings.

The regression has a few hundred parameters and recovers contact maps well. The
interpretation: **contact information is linearly decodable from attention**,
meaning the model represents it explicitly rather than in some deeply entangled
form. Specific heads specialise in contacts; others attend to local structure or
to sequence-position patterns.

Note what this experiment does *not* show. Linear decodability with supervision
from known structures means the information is present, not that the model uses
it in the way you would want, and not that the mapping generalises to families
unlike the ones used to fit the probe. Probing results always carry this caveat,
and module 23 is partly a response to it.

## Why perplexity is the right training metric and the wrong evaluation metric

Perplexity — the exponentiated average negative log-likelihood per token —
measures how surprised the model is by held-out sequences. It is the correct
training signal and it is a poor stand-alone measure of usefulness, for reasons
specific to proteins.

**Perplexity is dominated by easy positions.** Conserved catalytic residues are
nearly deterministic; the model gets them right and gains little. Surface
positions are nearly uniform over compatible residues, and no model can do better
than the true entropy. Most of the achievable improvement lies in a middle band.

**Family frequency skews it.** These corpora are dominated by a few enormous
families — most severely UniParc, which is unclustered, and progressively less so
in UniRef90 and UniRef50.
Perplexity averaged over a random sample largely measures performance on those.

**It does not decompose by capability.** A model can improve perplexity by better
modelling of signal peptides and transmembrane segments while getting no better
at long-range contacts.

**Key idea:** The scaling curves in the ESM-2 paper handle this correctly by
reporting perplexity *and* downstream structural accuracy, and showing they move
together. **The co-movement is the scientific claim, not either curve.** A
perplexity curve alone is compatible with a model that is getting better at
signal peptides; an accuracy curve alone is compatible with better
task-specific fitting. Only the two moving together supports "structural
understanding emerges as a by-product of sequence modelling", which is the
sentence the paper is actually arguing for.

## The single-sequence structure prediction gap, quantitatively

The comparison usually reported is average accuracy, which understates the
structure of the difference. What matters is the *shape* of the degradation.

Both AlphaFold2 and ESMFold degrade as the number of available homologs falls.
For AlphaFold2 the mechanism is direct — a shallow MSA carries less
coevolutionary signal. For ESMFold the mechanism is indirect but similar — a
family poorly represented in training is poorly modelled.

What follows is that ESMFold does **not** rescue orphan proteins in the way the
slogan suggests. Its advantage on metagenomic sequences is coverage and
throughput — it can be run on 600 million sequences, which is not feasible with
per-sequence database search — rather than superior accuracy in the low-homology
regime.

Two cautions about how strongly to state this. The claim that the gap is *exactly
constant* across MSA depth is not something the ESM-2 paper establishes, and its
own reported numbers point the other way: the CASP14 gap (0.85 versus 0.68) is
much wider than the CAMEO gap (0.88 versus 0.83), and CASP14 targets are the
harder, sparser-homology ones. The defensible statement is that the gap does not
*close* at low depth, and probably widens.

Reading any paper in this area, the plot to look for is accuracy against
$N_{\text{eff}}$ for both methods on the same targets. If it is absent, the
average is hiding the interesting structure — and that plot is the one that would
settle the question above.

## The linguistic analogy: how far it goes

Worth being precise, since the analogy is used loosely.

**Where it holds:**
- Sequences over a finite alphabet with strong local and long-range statistical
  structure.
- Masked prediction as a self-supervised objective that forces representation of
  that structure.
- A meaningful notion of likelihood, giving zero-shot scoring.
- Transferable representations.

**Where it breaks:**
- **There is no compositional semantics.** Protein "meaning" is a 3-D structure
  and a biochemical activity, not a compositional function of the tokens in the
  way sentence meaning is of words.
- **There is no discourse or document structure**, so long-context reasoning has
  no analogue; a 300-residue protein is not a paragraph.
- **The data is not generated by speakers optimising for communication.** It is
  generated by evolution optimising for reproduction, filtered through selection
  and drift. Sequence frequency reflects phylogeny — how much a lineage
  radiated — as much as function.

That last point produces a concrete artefact: model likelihoods are biased toward
heavily sampled clades. A sequence from a well-studied organism scores higher than
an equally functional one from an under-sampled lineage. For variant effect
prediction within one protein this cancels out, since you compare mutant to wild
type in the same context. For comparisons *across* proteins it does not, and
using raw model likelihood to rank different proteins is a mistake that gets made
regularly.

## What this means for the design modules

Two connections back.

Language models give a **sequence prior** that design methods can use. Filtering
designed sequences by language-model likelihood improves expression and
solubility rates, because the model has learned what real proteins look like
including all the constraints structure-based methods ignore (module 15's
theory notes made this argument about inverse folding; it applies here too).

And they give an **optimisation target** with the hazard of module 16: a design
loop that maximises language-model likelihood will produce sequences that look
maximally typical, which means it will regress toward the model's idea of a
generic protein rather than toward the function you wanted. The corrective, as
always, is a verifier that is not the thing being optimised.
