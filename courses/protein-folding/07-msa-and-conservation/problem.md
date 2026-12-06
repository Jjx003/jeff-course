Module 6 compared two sequences and got a number — 33 % identity — that was real
signal and barely distinguishable from noise. The fix is not a cleverer matrix.
The fix is more sequences.

Stack a few hundred homologues into a **multiple sequence alignment** and each
column becomes a little sample of what evolution has been willing to tolerate at
that position. Columns that never change are load-bearing. Columns that change
freely are not. That single observation carried the field for thirty years, and
it is still the signal AlphaFold2 runs on.

## What to build

Given a small MSA of six globin-like sequences, print:

1. The dimensions, `N` sequences × `L` columns.
2. The **per-column Shannon entropy** in bits, the most common residue, and how
   often it appears.
3. The **five most-conserved columns** — lowest entropy, ties broken by ascending
   column index.

Parse with `Bio.AlignIO` into a `MultipleSeqAlignment`, then walk the columns
with `align[:, col_idx]`. The entropy itself is plain Python: `Counter` and
`math.log2`.

## Input

Every sequence is exactly 20 columns, no gaps:

```text
>seq1
VLSPADKTNVKAAWGKVGAH
>seq2
VLSAEDKTNVKAAWAKVGAH
>seq3
VLSPGDKTNVKAEWGKVNAH
>seq4
VLSPADKTNVKAAWGKLGAH
>seq5
VLSPADKLDVKAAWGKVDAH
>seq6
ILSPADKTNVAAAWAKVGAH
```

These are synthetic but globin-flavoured — small mutations away from one
hypothetical ancestor. A real jackhmmer or HHblits alignment runs to thousands of
sequences with heavy gap content; six is small enough to check by hand, which is
the point.

Here is what you are about to compute:

![Two panels. Top, a bar chart of per-column Shannon entropy across the twenty columns, green where a column is perfectly conserved, amber where it varies a little, red where it varies freely, with a dashed line at the 2.58-bit ceiling. Bottom, the six aligned sequences drawn as coloured cells, green for invariant columns and red for residues that differ from their column's consensus, with the entropy in bits printed under each column.](/courses/protein-folding/07-conservation-entropy.svg)

## The conservation score

For column $i$, let $p_{a,i}$ be the fraction of sequences carrying amino acid
$a$ there. The **Shannon entropy** in bits:

$$H_i = -\sum_{a} p_{a,i} \, \log_2 p_{a,i}$$

summed over the residues that actually appear. Every sequence agreeing gives
$H_i = 0$. Six sequences all differing gives $\log_2 6 \approx 2.58$, the ceiling
for this alignment.

| Pattern in a column | $H$ (bits) |
|---|---|
| 6 / 0 — perfectly conserved | $0.0000$ |
| 5 / 1 split | $0.6500$ |
| 4 / 2 split | $0.9183$ |
| 4 / 1 / 1 split | $1.2516$ |

> **Try it:** verify the 5/1 case by hand before you run anything.
>
> **Answer:** $H = -\tfrac{5}{6}\log_2\tfrac{5}{6} - \tfrac{1}{6}\log_2\tfrac{1}{6}$.
> The first term is $-0.8333 \times (-0.2630) = 0.2192$, the second is
> $-0.1667 \times (-2.585) = 0.4308$. Sum: $0.6500$ bits. Note how little entropy
> one dissenting sequence in six actually buys — which is exactly why six
> sequences is a thin sample and thousands is the real regime.

## Required output (exact)

```text
MSA: 6 sequences x 20 columns

Per-column Shannon entropy (bits):
Col  0  H=0.6500  most_common=V (5/6)
Col  1  H=0.0000  most_common=L (6/6)
Col  2  H=0.0000  most_common=S (6/6)
Col  3  H=0.6500  most_common=P (5/6)
Col  4  H=1.2516  most_common=A (4/6)
Col  5  H=0.0000  most_common=D (6/6)
Col  6  H=0.0000  most_common=K (6/6)
Col  7  H=0.6500  most_common=T (5/6)
Col  8  H=0.6500  most_common=N (5/6)
Col  9  H=0.0000  most_common=V (6/6)
Col 10  H=0.6500  most_common=K (5/6)
Col 11  H=0.0000  most_common=A (6/6)
Col 12  H=0.6500  most_common=A (5/6)
Col 13  H=0.0000  most_common=W (6/6)
Col 14  H=0.9183  most_common=G (4/6)
Col 15  H=0.0000  most_common=K (6/6)
Col 16  H=0.6500  most_common=V (5/6)
Col 17  H=1.2516  most_common=G (4/6)
Col 18  H=0.0000  most_common=A (6/6)
Col 19  H=0.0000  most_common=H (6/6)

Top 5 most-conserved columns (lowest entropy):
Col  1  'L' frequency 6/6
Col  2  'S' frequency 6/6
Col  5  'D' frequency 6/6
Col  6  'K' frequency 6/6
Col  9  'V' frequency 6/6
```

## What you should take away

- An MSA stacks related sequences so that **columns** represent homologous
  positions. Column statistics carry signal no single sequence can.
- **Low entropy means the position is load-bearing.** Conserved columns are
  typically buried, catalytic, or structurally critical. The invariant `W` at
  column 13 stands in for the globin `WGK` tryptophan — position A12, near the
  end of the A helix, wedged into the hydrophobic core where nothing else fits.
- Almost every classical protein method — PSI-BLAST, GREMLIN, EVfold,
  AlphaFold2's MSA stack — is ultimately reading these columns. Module 16 shows
  you the exact operation, the **outer product mean**, by which AlphaFold2 turns
  column statistics into geometry.
- And the whole argument of modules 11–17 is that a large enough language model
  absorbs this signal into its weights, so you never have to build the alignment
  at all.
