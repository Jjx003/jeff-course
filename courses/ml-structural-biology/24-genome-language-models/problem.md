# Genome language models

Protein language models take the protein as the unit. Genome language models
drop one level, to nucleotides, and take the genome as the unit. This is not a
small change of alphabet — it changes the length scale of the problem by three to
six orders of magnitude and brings in everything protein sequence leaves out:
regulation, non-coding elements, gene order, and the architecture of a genome as
a whole.

Brixi et al.'s Evo 2 (Nature 2026) is the current reference point, and this module
uses it to examine what modelling at that scale does and does not demonstrate.

![Scale ladder from a codon through a gene, an operon, and a chromosome to a genome, with the context lengths each requires marked against model capabilities](/courses/ml-structural-biology/24-genome-scale.svg)

*Each rung requires a longer context than the last. A model that cannot hold a
gene cannot see a promoter's relationship to what it regulates; a model that
cannot hold a chromosome cannot see genome architecture at all.*

## Learning objectives

By the end of this module you should be able to:

- explain why nucleotide-level modelling needs a very long context;
- describe why a pure transformer is impractical there and what a hybrid
  architecture provides;
- state Evo 2's scale and capabilities accurately;
- evaluate what generating a genome-scale sequence demonstrates;
- describe the biosecurity considerations that this class of model raises.

## Why the context problem is severe

Consider what has to fit in the window to be modelled at all:

| Unit | Typical length in nucleotides |
|---|---|
| Codon | 3 |
| Average protein-coding gene (bacterial) | ~1,000 |
| Human gene with introns | $10^4$–$10^6$ |
| Bacterial operon | $10^3$–$10^4$ |
| Regulatory element to its target gene | $10^3$–$10^6$ |
| Bacterial genome | $10^6$–$10^7$ |
| Human chromosome | $10^8$ |

A protein language model working on a 300-residue protein handles 300 tokens. The
equivalent coding sequence is 900 nucleotides — and that is the *easy* case,
because the interesting genomic phenomena are the long-range ones. An enhancer
can sit hundreds of kilobases from the gene it regulates. Modelling that
relationship requires holding both in context.

So genome models need context lengths in the $10^5$–$10^6$ range as a matter of
biology, not of convenience.

![Ribbon rendering of a B-form DNA dodecamer duplex, two antiparallel sugar-phosphate backbones in green and blue winding around each other with the base pairs drawn as flat blocks stacked between them](/courses/ml-structural-biology/struct-bdna-dodecamer-1bna.png)

*Twelve base pairs: PDB `1BNA`, the Drew–Dickerson dodecamer at 1.9 Å. Every
model in this module operates on the sequence of those bases and nothing else —
one token per base, and a human chromosome is ten million times longer than what
is drawn here. Structure image from PDBe/RCSB PDB.*

## Architecture: why not a plain transformer

Attention costs $O(n^2)$ in sequence length. At $n = 10^6$, an attention matrix
has $10^{12}$ entries. Even with flash attention avoiding materialisation, the
compute is prohibitive, and the memory for the KV cache during generation grows
linearly in a context this long.

The alternatives, and what each gives up:

| Approach | Cost | Trade |
|---|---|---|
| Full attention | $O(n^2)$ | Exact global mixing, impractical at $10^6$ |
| Sparse / windowed attention | $O(n\sqrt{n})$ or $O(nw)$ | Cheap, but long-range paths become indirect |
| State-space models (S4, Mamba) | $O(n)$ | Linear, with a fixed-size state that bounds recall |
| Long convolutions (Hyena) | $O(n\log n)$ via FFT | Long-range mixing without quadratic cost, data-independent filters |
| **Hybrid** | mixed | Convolutional layers for cheap long-range mixing, a few attention layers for precise retrieval |

Evo 2 uses **StripedHyena 2**, a hybrid interleaving convolutional operators with
attention layers, supporting context up to a million tokens at single-nucleotide
resolution.

Two design points worth understanding.

**Single-nucleotide resolution is a deliberate choice.** Earlier DNA models used
$k$-mer tokenization to shorten sequences. That destroys the ability to reason
about single-base changes, which is exactly what variant effect prediction
requires, and it interacts badly with reading frames — a $k$-mer boundary in the
wrong place scrambles codon structure. Byte-level modelling keeps the resolution
and pays for it in sequence length, which the architecture then has to absorb.

**The hybrid is doing genuine work.** Convolutional operators mix information
across long distances cheaply but with data-independent filters; attention
retrieves specific distant content but costs quadratically. Biological sequence
needs both: broad statistical context over megabases, and precise reference to a
specific distant site. This is the same argument that produced hybrid
architectures in language modelling, arriving at similar answers because the
underlying trade-off is the same.

## Evo 2's scale and results

**Training data.** OpenGenome2, roughly 9.3 trillion nucleotides spanning
bacteria, archaea, eukaryotes and phage. The *dataset* is 9.3 T nt; the models
were trained on **8.8 trillion tokens** of it, so the two figures are not
interchangeable even though tokens are single nucleotides here — genuinely all domains of life, which is
the paper's title claim and a real departure from Evo 1's prokaryotic focus.

**Models.** 7 billion and 40 billion parameters, with context up to 1 million
tokens.

**Zero-shot variant effect prediction.** The same idea as module 22, one level
down: score a variant by the model's likelihood. Evo 2 predicts the functional
impact of mutations across coding and non-coding regions, including clinically
relevant human variants such as those in *BRCA1*, without supervised training on
variant labels. The non-coding part is the notable extension — protein language
models are structurally unable to say anything there, and non-coding variants are
the majority of what genome-wide association studies find and cannot interpret.

**Interpretability.** Sparse autoencoders applied to Evo 2's activations, exactly
the method from module 23, recover features corresponding to biological elements
— exon–intron boundaries, transcription factor binding motifs, and, notably,
features tracking protein secondary structure. A DNA model that has learned about
$\alpha$-helices is a striking result: the model was never shown a protein, let
alone a structure, and the information had to be inferred from codon statistics
in coding regions.

**Generation.** Sequences at genome scale — mitochondrial genomes, minimal
bacterial genomes, and yeast chromosome-scale sequences — with plausible gene
content and organisation.

**Inference-time guidance.** Generation steered by an external predictor, in the
paper's case to design sequences with specified epigenomic properties. This is the
guidance pattern from module 12 in a sequence setting: an external scorer shapes
generation without retraining.

## What genome-scale generation demonstrates

The claim needs careful reading, and this is the seminar's main argument.

**What it does show.** The model has learned genome architecture at a level that
lets it produce sequences with correct large-scale organisation: genes in
plausible arrangements, appropriate density of coding regions, recognisable
regulatory structure, plausible codon usage. That is a real and non-trivial
capability, and it is not something you could get from a short-context model.

**What it does not show.** That the generated sequence would function. Sequence
plausibility and biological viability are different properties, and the Evo 2
paper's generation results speak only to the first.

The right comparison is Craig Venter's synthetic cell work, where a minimal
bacterial genome was designed, chemically synthesised, and booted in a host cell —
which took years and revealed that a substantial number of essential genes had
unknown function. That is the standard for "designed a genome". Generation at
genome scale is a necessary step toward it and is not the same claim.

The honest framing, which the paper largely adopts: generation demonstrates the
model's learned distribution captures multi-scale organisation, and it produces
candidate sequences worth testing.

### The follow-up that closed part of the gap

That last sentence is not the end of the story, and the update is instructive
about how fast this particular gap can close.

In September 2025, Hie's group and collaborators used Evo 1 and Evo 2 to generate
whole bacteriophage genomes on a ΦX174 template, chemically synthesised the
candidates, and transfected them into *E. coli*. Of roughly 302 designs, **16
produced viable, propagating phage**, some replicating substantially faster than
the natural template; cryo-EM showed one using an evolutionarily distant
packaging protein, and a cocktail of the designs overcame ΦX174 resistance in
three bacterial strains. Published as *Generative design of bacteriophages with
genome language models* (Science, doi `10.1126/science.aec2657`).

So the honest position as of now is narrower and more interesting than "untested":

- For a **~5 kb viral genome on a natural template**, generation-to-viability has
  been demonstrated, at a success rate of roughly 5%.
- For a **megabase-scale bacterial genome generated without a template**, it has
  not. That remains the Venter-scale claim, and the distance between 5 kb and 1 Mb
  is not a matter of scaling up the same experiment.

Note also what the 5% tells you: the model is a *candidate generator*, and the
selection is done by the wet lab. That is a real and useful capability, and it is
still not the same thing as designing a genome that works.

Two lessons worth carrying out of this. First, "no one has tested it yet" is the
most perishable kind of claim in a fast-moving field — it is a statement about
the calendar, not about the method, and it should always be dated. Second, when
the test does arrive, read what was actually tested: a templated 5 kb phage is
enormous evidence about phages and weak evidence about chromosomes.

## Biosecurity

This class of model raises dual-use concerns more directly than anything else in
this track, and the field's handling of it is worth knowing.

**The concern.** A model that can generate functional genomic sequence and
predict the effect of variants could in principle assist in designing or
enhancing pathogens.

**Evo 2's mitigation.** Sequences of eukaryote-infecting viruses were excluded
from the training data, so the model has not learned their sequence
distributions. This is a deliberate capability limitation accepted at the cost of
coverage.

**Why this is the interesting part.** It is one of the clearer examples in
computational biology of a research group constraining a model's training data
for safety reasons and saying so in the paper. The trade is real: excluding viral
sequences means the model is less useful for legitimate virology.

**The limits of the approach.** Exclusion is not a guarantee — capabilities can
generalise from what remains, since the biology of viral and non-viral sequence is
not disjoint. And the mitigation is only as durable as the norm; an open-weights
model trained without the exclusion would not have it.

The broader questions — how to release such models, what evaluations should
precede release, whether structured access is workable — are live and unsettled.
They belong in a seminar on this material rather than being deferred to a policy
appendix, because the people building these systems are the ones who can see the
capability boundary most clearly.

## Recap

- Genome modelling needs $10^5$–$10^6$ token contexts because the biology —
  regulation, gene architecture, genome organisation — lives at those scales.
- Quadratic attention is impractical there; a hybrid of long convolutions and a
  few attention layers gives cheap long-range mixing plus precise retrieval.
- Single-nucleotide resolution is required for variant effect prediction and
  costs sequence length, which the architecture must absorb.
- Evo 2: 7B and 40B parameters, an OpenGenome2 corpus of ~9.3 trillion nucleotides
  across all domains with ~8.8 trillion tokens trained on,
  1M-token context, zero-shot variant effects including non-coding regions,
  SAE-recovered biological features, genome-scale generation, and inference-time
  guidance.
- Genome-scale generation demonstrates learned multi-scale organisation; it does
  not demonstrate function, and the standard for that is a synthesised, booted
  genome.
- Excluding eukaryote-infecting viruses from training is a deliberate,
  cost-bearing safety measure, and its limits are worth arguing about.

Next: the part of the problem that sequence models cannot reach — the physics of
ensembles.
