## Long convolutions and the Hyena operator

The mechanism behind the "cheap long-range mixing" claim, since it is unfamiliar
to most people arriving from transformer work.

A convolution of a length-$n$ sequence with a length-$n$ filter is $O(n^2)$
directly, but $O(n\log n)$ via the FFT:

$$(h * u)[t] = \sum_{s} h[t-s]\,u[s] \quad \Longleftrightarrow \quad \widehat{h*u} = \hat{h}\cdot\hat{u}$$

So a **global** convolution — one whose filter spans the entire sequence — costs
$O(n\log n)$. That is the key: unlike a windowed attention pattern, a long
convolution genuinely mixes information across the whole sequence, at
near-linear cost.

The catch is that the filter is **data-independent**: $h$ does not depend on the
input, unlike attention weights which do. Hyena's answer is to make the operator
a composition of long convolutions and elementwise multiplicative gating by
input-dependent projections, so the overall operation is input-dependent even
though each convolution is not. The filters themselves are generated implicitly
by a small network from positional encodings, so a length-$10^6$ filter does not
require $10^6$ parameters.

What you still lose: precise **associative recall** — "find the specific token
that matched this key 400,000 positions ago" — is what attention does well and
convolutional mixing does not. That is why the hybrid keeps some attention
layers. The empirical picture across long-context architectures is consistent:
convolutional or state-space layers handle the bulk of the sequence cheaply, and
a small number of attention layers supply the retrieval the others cannot.

## Tokenization: why $k$-mers fail for DNA

Earlier genomic models used $k$-mer or byte-pair tokenization to compress
sequences. The problems are specific and instructive.

**Single-base resolution is lost.** A point mutation changes which $k$-mer token
appears, and the model's representation of that token has no compositional
relationship to the original's. Variant effect prediction — the main application
— becomes ill-posed.

**Reading frames break.** Codons are triplets. A tokenizer with a frame-agnostic
vocabulary produces different tokenizations of the same coding sequence depending
on where it starts, so the model must learn frame invariance from data instead of
having it structurally.

**Vocabulary size grows exponentially.** $4^k$ tokens for $k$-mers: 1,024 at
$k=5$, over a million at $k=10$. The embedding table becomes the dominant
parameter cost, and rare $k$-mers are badly estimated.

**The alphabet is tiny anyway.** DNA has four symbols. The compression benefit of
subword tokenization in natural language comes from a large vocabulary of
frequent multi-character units; there is much less to gain here.

So byte-level modelling is the right choice, and the cost — sequences three times
longer than the equivalent protein sequence, in a domain that already needs long
contexts — is exactly what forces the architectural work above.

## What a DNA model can see that a protein model cannot

Worth enumerating, because it is the substantive argument for working at this
level rather than a scaling one.

- **Non-coding sequence.** Roughly 98% of the human genome does not code for
  protein, and it contains promoters, enhancers, silencers, insulators, and the
  binding sites that determine when and where genes are expressed. A protein
  model cannot represent any of it.
- **Regulatory relationships.** Which promoter drives which gene, and what
  transcription factors act on it.
- **Splicing.** Exon–intron boundaries and alternative splicing, which determine
  which protein isoform is produced. Splice-site variants are a major class of
  disease mutations and are invisible to protein-level analysis unless you already
  know the resulting protein.
- **Codon usage and translational efficiency.** Synonymous mutations do not
  change the protein and do change expression level, folding kinetics
  co-translationally, and mRNA stability.
- **Genome architecture.** Operon structure in bacteria, gene order, repeat
  content, mobile elements.
- **RNA genes.** Everything that functions as RNA and never becomes protein.

The corresponding cost is dilution. A protein language model spends all of its
capacity on the roughly 2% of genomic content that codes for protein; a genome
model spreads capacity across everything. Whether the trade pays depends on the
task, and for pure protein-structure questions the protein-level models remain
better.

## Zero-shot variant effects in non-coding regions

The extension that matters clinically, and it is worth being precise about what
it does and does not solve.

Genome-wide association studies find that the large majority of disease-associated
variants sit in non-coding regions. Interpreting them has been the field's
central bottleneck: you know a variant is associated with a phenotype, and you do
not know which gene it affects or how.

A genome language model gives a likelihood-based score for any variant anywhere,
which is a genuine advance over having nothing. What it does not give:

- **Mechanism.** A low-likelihood non-coding variant is flagged as unusual. Why
  it matters — which transcription factor no longer binds, which gene changes
  expression, in which cell type — is not answered.
- **Cell-type specificity.** Regulatory effects are highly tissue-specific, and a
  model trained on genome sequence alone has no representation of cell state.
- **Direction of effect.** Whether expression goes up or down.

So the honest positioning is as a **prioritisation** tool: rank variants for
follow-up, rather than explain them. Reported benchmarks, including clinical
variant classification tasks, should be read with the question of what the
baseline was — conservation-based scores have been available for two decades and
are strong.

## Placing this back in structural biology

This is a structural biology track, so it is fair to ask why a genome model
belongs in it. Three reasons.

**The SAE result.** Evo 2's features include protein secondary structure,
recovered from nucleotide sequence with no structural supervision. That is a
statement about how much structural information is latent in genomic data and
about the transferability of the interpretability methods from module 23.

**Design at the genome level is the eventual endpoint of the design section.**
Modules 15–17 design proteins. Delivering a designed protein into a cell requires
regulatory sequence, codon optimisation, and integration into a genome — all
genome-level design problems. A model that spans both levels is the natural tool.

**The multimodal direction.** ESM-3 (module 22's theory notes) unified sequence,
structure and function tokens for proteins. The same logic extends downward: a
model over DNA, RNA, protein sequence and structure jointly is the obvious next
object, and both lineages are converging on it. Whether unification helps or
merely dilutes is one of the genuinely open questions the seminar should end on.
