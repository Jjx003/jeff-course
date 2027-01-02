## From a pairwise alignment to columns

Start with the smallest case. Align the two toy sequences `AC` and `AGC`. They
have different lengths, so one gap is needed, and the best placement puts it
opposite the `G`:

```text
         col 0  col 1  col 2
seq 1    A      -      C
seq 2    A      G      C
```

Read it **column by column**, not letter by letter. Column 0 claims the two `A`s
are the same ancestral position; column 2 says the same of the `C`s; column 1
says seq 2 has an extra residue (or seq 1 lost one) there. The gap character
`-` is a placeholder meaning "no residue at this position in this sequence" —
it is not an amino acid, and it does not advance that sequence's own residue
numbering. So column index and residue index diverge as soon as a gap appears:
`C` is the second residue of the first sequence (Python index 1). In `A-C` it occupies the third alignment column (Python index 2).

An MSA is this same picture with more rows. Adding a third sequence `AGC` gives
column 1 the contents `{-, G, G}`; every column is now a small sample.

**Worked entropy, one column.** Take a column holding `A, A, G` (ignore gaps
for now). Then $p_A = 2/3$, $p_G = 1/3$, and

$$
H = -\tfrac{2}{3}\log_2\tfrac{2}{3} - \tfrac{1}{3}\log_2\tfrac{1}{3}
\approx 0.390 + 0.528 = 0.918 \text{ bits.}
$$

A column of `A, A, A` gives $0$ bits; `A, G, C` gives $\log_2 3 \approx 1.585$,
the ceiling for three rows. The formula is defined properly below.

**Pitfall:** the lab's six-sequence MSA is synthetic and gap-free so the
arithmetic can be checked by hand. It has no gaps to decide about, no
near-duplicate rows to down-weight, and too few rows for the entropy values to
be stable estimates — one extra sequence can move a column from 0 to 0.59 bits.
Treat its numbers as a demonstration of the calculation, not as evidence about
real globins.

## What an MSA actually is

A stack of sequences, padded with gaps so that every row has the same length and
homologous positions share a column:

```text
        col 0   col 1   col 2   ...   col L-1
seq 1   V       L       S       ...   H
seq 2   V       L       S       ...   H
seq 3   M       G       L       ...   H
...
seq N   V       E       K       ...   Y
```

Where pairwise alignment lines up two sequences, an MSA lines up hundreds to
thousands of homologues of one query. Building a good one is not cheap — minutes
to hours against real databases — and this course consumes pre-built alignments
rather than constructing them.

The tools you will meet:

- **HHblits** — iterative profile-HMM search against clustered UniRef. Slow,
  high recall, still the quality bar.
- **jackhmmer** — iterative HMM search from HMMER; AlphaFold2's pipeline leans on
  it.
- **MMseqs2** — much faster over large databases, and what ColabFold's hosted MSA
  service runs on. This is the practical choice if you are folding more than a
  handful of proteins.

A production AlphaFold2 MSA might be a $10{,}000 \times 400$ matrix: one query
and 9,999 relatives spanning hundreds of millions of years.

**Key idea:** the MSA is where the compute goes. For most targets, building the
alignment costs more wall-clock than running the network on it. That single
economic fact is what makes module 18's "delete the MSA" argument interesting
rather than merely clever.

## Two conservation scores

**Frequency of the most common residue** is the simple one:

$$f_i = \max_a \frac{n_{a,i}}{N}$$

One means every sequence agrees; $1/N$ means they all differ.

**Shannon entropy** is what almost every published method uses:

$$H_i = -\sum_a p_{a,i} \, \log_2 p_{a,i}, \qquad p_{a,i} = \frac{n_{a,i}}{N}$$

Base 2 gives **bits**, which is the bioinformatics convention; natural log gives
nats. For protein MSAs $H_i$ runs from 0 to $\log_2 20 \approx 4.32$, though the
ceiling is never reached in practice because amino-acid frequencies are far from
uniform even at unconstrained sites.

The complementary quantity, **information content** $\log_2 20 - H_i$, is what
gets plotted as a **sequence logo** — the stacked-letter figure in every
protein-domain paper, where each letter's height is proportional to its
contribution. Schneider & Stephens introduced it in 1990 and it has not been
improved on.

## Gaps, and three defensible ways to handle them

Real alignments are mostly gaps in places. Your options:

1. **Skip them.** Compute entropy over the residues actually present. Fine when
   gaps are rare; this is what the exercise does implicitly.
2. **Treat `-` as a 21st symbol.** A mostly-gap column then reads as strongly
   conserved — "this position usually does not exist" — which is genuinely the
   right answer for some structural inference.
3. **Reweight the sequences.** If one species has been heavily sequenced, its
   near-duplicates will dominate every column. Serious tools down-weight
   redundant sequences before counting; GREMLIN and the DCA family all do this.

**Pitfall:** option 3 is not optional at scale. A "deep" MSA of 10,000 sequences
that is really 300 distinct organisms plus 9,700 near-duplicates has the
statistical power of 300, and every conservation number you compute from it
without reweighting is overconfident. Effective sequence count $N_{\text{eff}}$,
not row count, is the number that matters.

## Conserved means load-bearing

> **Key idea:** A conserved column in a diverse family can suggest a constraint worth investigating. Related sequences can also agree simply because they have a recent common ancestor.

Three canonical cases:

- **Active sites.** The catalytic Asp–His–Ser triad of the serine proteases is
  essentially invariant across the whole superfamily. Mutate any one and the
  enzyme stops.
- **The buried core.** Turning a core `L` into a `K` typically destroys the
  fold — you have put a charge where there is no water. Surface residues tolerate
  substitution far more readily. Module 1's hydrophobicity rule, showing up as
  evolutionary statistics.
- **Disulfides.** Both cysteines of a bridge appear as conserved `C` columns, and
  scanning an alignment for *paired* conserved cysteines is a real structural
  fingerprinting trick.

The converse is equally informative: **variable columns are variable for a
reason too.** They are surface loops where identity does not matter, or
specificity-determining positions where different family members diverged on
purpose. A design method that treats all variation as noise will get those wrong.

## Co-evolution: the signal in pairs of columns

Single-column conservation tells you which positions matter alone. The richer
signal is in *pairs*.

If columns $i$ and $j$ are in physical contact in the folded protein, a mutation
at $i$ that disrupts the contact tends to be compensated by a mutation at $j$.
Over evolutionary time the two columns become statistically dependent. Detect
that with **mutual information**:

$$I(i, j) = \sum_{a, b} p_{ab,ij} \, \log_2 \frac{p_{ab,ij}}{p_{a,i}\, p_{b,j}}$$

High $I(i,j)$ means the columns are not independent, and therefore that the
residues are plausibly in contact.

**Pitfall (why mutual information alone does not work):** correlation is
transitive and contact is not. If $i$ touches $k$ and $k$ touches $j$, then $i$
and $j$ will show high mutual information while being nowhere near each other.
Raw MI contact maps are dominated by these phantom chains. Direct Coupling
Analysis, PSICOV and GREMLIN all exist to strip the indirect couplings out by
fitting a *global* model to the alignment rather than looking at pairs in
isolation — and they are the direct ancestors of AlphaFold2's pair
representation.

## Why this matters for the rest of the course

1. **Protein language models are MSA replacements.** The claim of modules 11–18
   is that ESM-2's weights, trained on hundreds of millions of individual
   sequences, implicitly contain the same conservation and co-evolution signal —
   without the database search at inference time.
2. **Evotuning still helps.** Even with a pretrained PLM, fine-tuning it on one
   protein family's alignment improves downstream accuracy. Module 26's pipeline
   does exactly this.
3. **Conservation is a design prior.** When designing, you generally leave
   conserved positions alone and explore at the variable ones. Modules 23 and 26
   lean on this heavily — and module 23's ProteinMPNN gives you a principled
   version of the same instinct.
