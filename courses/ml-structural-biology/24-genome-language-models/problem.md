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

**Key idea:** The context length is set by the biology, not by the engineering.
Protein language models got away with short contexts because a protein *is* a
short sequence; a genome model that cannot hold a megabase cannot see the
relationship a megabase-distant enhancer has to its gene, and therefore cannot
represent regulation at all. That is why context length is the architectural
question in this module rather than a tuning detail — $10^5$–$10^6$ tokens is a
requirement handed down by the object being modelled.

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

**Training data.** OpenGenome2, about **8.8 trillion base pairs** spanning
bacteria, archaea, eukaryotes and phage — genuinely all domains of life, which
is the paper's title claim and a real departure from Evo 1's prokaryotic focus.

Note the two figures and keep them straight, because they are easy to swap: the
*dataset* is 8.8 T bp, and the models were trained on **more than 9.3 trillion
tokens** — more tokens than the dataset has nucleotides. The excess is not a
typo and not a tokenizer artefact (tokens are single nucleotides here); it comes
from the two-phase training schedule, a short-context pretraining pass followed
by a long-context extension pass, which sees some of the corpus more than once.
Dataset size and token budget are different quantities and neither substitutes
for the other.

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
features tracking protein secondary structure. A DNA model that has learned
something about protein secondary structure is a striking result: the model was
never shown a protein, let alone a structure, and the information had to be
inferred from codon statistics in coding regions. (The paper describes these as
protein-structure features; be careful not to upgrade that into a claim about
specific named elements, which is more than the published evidence states.)

**Generation.** Sequences at genome scale — mitochondrial genomes, minimal
bacterial genomes, and yeast chromosome-scale sequences — with plausible gene
content and organisation.

**Inference-time guidance.** Generation steered by an external predictor, in the
paper's case to design sequences with specified epigenomic properties. This is
the guidance pattern from module 12 in a sequence setting: an external scorer
shapes generation without retraining. Note that these designs were *tested* —
the Nature version reports experimentally validated chromatin accessibility
patterns for sequences generated under predictor guidance with inference-time
search. That matters for the argument in the next section, where the key
distinction turns out to be which generation result you are talking about.

## What genome-scale generation demonstrates

The claim needs careful reading, and this is the seminar's main argument.

**What it does show.** The model has learned genome architecture at a level that
lets it produce sequences with correct large-scale organisation: genes in
plausible arrangements, appropriate density of coding regions, recognisable
regulatory structure, plausible codon usage. That is a real and non-trivial
capability, and it is not something you could get from a short-context model.

**What it does not show.** That the generated sequence would function.

**Pitfall:** Sequence plausibility and biological viability are different
properties, and the *genome-scale* generation results speak only to the first —
no generated mitochondrial, minimal-bacterial or yeast-chromosome sequence has
been synthesised and booted. Be precise about which result you are discussing,
because the same paper's shorter epigenome-guided designs *were* synthesised and
assayed. "Evo 2's generated sequences were never tested" is now false as a blanket
statement and true of the genome-scale ones, and a seminar that blurs the two
will be corrected from the floor.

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

King et al. — Hie's group and collaborators — used Evo 1 and Evo 2 to generate
whole bacteriophage genomes on a ΦX174 template, chemically synthesised the
candidates, and transfected them into *E. coli*. Of roughly 300 synthesised
designs, **16 produced viable, propagating phage** (about 5%), some replicating
substantially faster than the natural template; cryo-EM showed one using an
evolutionarily distant packaging protein, and a cocktail of the designs cleared
ΦX174-resistant *E. coli* where a cocktail of natural phages did not. First
posted as a preprint in September 2025 and published in August 2026 as
*Generative design of bacteriophages with genome language models*, Science 393,
eaec2657 (2026) — note the gap between those two dates, because citing the
preprint date as the publication year is exactly the error this section is about
to warn you against.

So the honest position as of now is narrower and more interesting than "untested":

- For a **~5 kb viral genome on a natural template**, generation-to-viability has
  been demonstrated, at a success rate of roughly 5%.
- For a **megabase-scale bacterial genome generated without a template**, it has
  not. That remains the Venter-scale claim, and the distance between 5 kb and 1 Mb
  is not a matter of scaling up the same experiment.

Note also what the 5% tells you: the model is a *candidate generator*, and the
selection is done by the wet lab. That is a real and useful capability, and it is
still not the same thing as designing a genome that works.

**Key idea:** Two lessons, and they are both about how to date a claim. "No one
has tested it yet" is the most perishable kind of statement in a fast-moving
field — it is a fact about the calendar, not about the method, so it should
always carry a date and should be re-checked before you repeat it. And when the
test does arrive, read what was actually tested: a templated 5 kb phage is
enormous evidence about phages and weak evidence about chromosomes. Both lessons
generalise to every "current state of the art" claim in this track.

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
- Evo 2: 7B and 40B parameters, an OpenGenome2 corpus of ~8.8 trillion base pairs
  across all domains, trained on more than 9.3 trillion tokens across two
  training phases,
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
