# Study guide

## Separate the two claims

Genome-scale generation supports two very different statements, and a great deal
of confused discussion comes from merging them:

1. *The model's learned distribution captures organisation at every scale from
   codon to chromosome.* Supported by the generation results.
2. *The model designed a functional genome.* Not supported by Evo 2's
   *genome-scale* generation results, which were never synthesised or tested. Be
   precise here: its shorter epigenome-guided designs **were** synthesised and
   assayed, with experimentally validated chromatin accessibility, so the
   blanket form of this claim is wrong.

Write both, and write the experiment that would move claim 2 from unsupported to
supported. That experiment — synthesis, transformation, viability — is the
standard, and knowing it keeps the discussion grounded.

Then note that the experiment has since been run, at one scale. King et al. in
Hie's group used Evo 1 and Evo 2 to generate ΦX174-templated phage genomes,
synthesised roughly 300 of them, and got 16 viable phages (Science 393,
eaec2657, 2026; preprint September 2025). So claim 2 is now *supported for a
templated 5 kb viral genome at ~5% yield* and still unsupported for a de novo
bacterial chromosome.

That is the shape of the skill this module is really teaching. "Nobody has tested
it" has a shelf life; "tested at this scale, on this kind of target, at this
success rate" does not. Prefer the second formulation even when the first is
currently true.

## Retrieval prompts

- Give the length in nucleotides of a bacterial gene, a bacterial genome, and a
  human chromosome.
- Why is quadratic attention impractical at $10^6$ tokens?
- What does a long convolution give you, at what cost, and what does it lose
  relative to attention?
- Give three reasons $k$-mer tokenization is wrong for DNA.
- Name four things a genome model can represent that a protein model cannot.
- What did sparse autoencoders find in Evo 2, and why is the protein-structure
  result notable given that the model never saw a protein?
- Which of Evo 2's generated sequences have been synthesised and tested, and
  which have not?
- What biosecurity measure did Evo 2 adopt, and what are its limits?

## Common traps

- **Treating a genome model as a better protein model.** Capacity is spread over
  everything; for protein structure questions, protein-level models are better.
- **Reading generation as design.** Statistical plausibility at every scale is not
  function.
- **Assuming non-coding variant scores explain mechanism.** They prioritise; they
  do not identify the gene, the cell type, or the direction of effect.
- **Ignoring the conservation baseline.** Conservation-based variant scores are
  strong and have been available for twenty years.
- **Believing data exclusion is a safety guarantee.** Capabilities can generalise
  from what remains, and the measure only holds for models that adopt it.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| Evo 2 parameters | 7 B and 40 B |
| Evo 2 training data | OpenGenome2 dataset ~8.8 trillion bp; models trained on >9.3 trillion tokens (two training phases) |
| Phage follow-up | ~300 synthesised, 16 viable (~5%); Science 393, eaec2657 (2026) |
| Evo 2 context | up to 1 million tokens, single-nucleotide resolution |
| Bacterial genome | $10^6$–$10^7$ nucleotides |
| Human chromosome | $\sim 10^8$ nucleotides |
| Non-coding fraction of human genome | ~98% |
| Long convolution cost | $O(n\log n)$ via FFT |

## Productive extension

Take a set of clinically classified variants — ClinVar pathogenic and benign,
split into coding and non-coding — and compare three scores: a genome language
model's likelihood ratio, a conservation score such as phyloP, and, for the
coding subset, a protein language model's masked log-odds.

The interesting result is not which wins overall but where they disagree. Coding
variants where the protein model and the genome model differ are usually
synonymous or splice-adjacent, and those are exactly the cases that motivate
working at the nucleotide level. Finding them yourself makes the argument in this
module concrete.
