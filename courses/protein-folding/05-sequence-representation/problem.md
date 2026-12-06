Four modules of biology; now some code. This one is deliberately easy — it exists
so that the tools are in your hands before the ideas get hard.

## What to build

Parse the FASTA below for **human myoglobin** and print a composition summary:

1. The UniProt header line, minus the leading `>`.
2. The sequence length.
3. The **count** and **percentage** of each of the 20 standard amino acids,
   alphabetically by one-letter code, percentages to one decimal place.
4. The most frequent amino acid, with its count.
5. The fraction of **hydrophobic** residues (`A V L I M F W`), as a percentage to
   one decimal place.

Use **Biopython** (`from Bio import SeqIO`) for the parsing. Do not write your own
FASTA parser — the whole point of the exercise is that you never should.

## Input

The starter file embeds the FASTA as a string literal; parse it with
`SeqIO.parse(io.StringIO(fasta), 'fasta')`.

```text
>sp|P02144|MYG_HUMAN Myoglobin OS=Homo sapiens OX=9606 GN=MB
MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASE
DLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKH
PGDFGADAQGAMNKALELFRKDMASNYKELGFQG
```

## Expected output (exact)

```text
Header: sp|P02144|MYG_HUMAN Myoglobin OS=Homo sapiens OX=9606 GN=MB
Length: 154

Composition:
  A:  12 (  7.8%)
  C:   1 (  0.6%)
  D:   8 (  5.2%)
  E:  14 (  9.1%)
  F:   7 (  4.5%)
  G:  15 (  9.7%)
  H:   9 (  5.8%)
  I:   8 (  5.2%)
  K:  20 ( 13.0%)
  L:  17 ( 11.0%)
  M:   4 (  2.6%)
  N:   3 (  1.9%)
  P:   5 (  3.2%)
  Q:   7 (  4.5%)
  R:   2 (  1.3%)
  S:   7 (  4.5%)
  T:   4 (  2.6%)
  V:   7 (  4.5%)
  W:   2 (  1.3%)
  Y:   2 (  1.3%)

Most frequent: K (count 20)
Hydrophobic fraction (AVLIMFW):  37.0%
```

## Before you run it: read the numbers

That output is worth ten seconds of attention before you produce it.

**One cysteine in 154 residues.** Myoglobin has no disulfide bridges — it does not
need them, because it folds in the reducing interior of a cell where disulfides
would not survive anyway. Secreted proteins look very different.

**Twenty lysines, two arginines.** Both are positively charged, so why the
ten-to-one split? Partly codon usage, partly that arginine's guanidinium group is
bulkier and binds more tightly to things; composition is not just chemistry.

**37 % hydrophobic**, which is the number you will compute. That is squarely
typical for a soluble globular protein, and it is the hydrophobic-core rule from
module 1 showing up as a summary statistic.

> **Try it:** before running the script, guess which letter is most common. Most
> people guess `L` (leucine), which is the most common amino acid across all
> proteins.
>
> **Answer:** here it is `K` at 20, with `L` second at 17. Myoglobin is unusually
> lysine-rich — it is a small, highly soluble, highly charged protein that has to
> stay dissolved at high concentration in muscle. Composition follows from what a
> protein has to do, not only from what proteins generally look like.

## What you should take away

- FASTA is `>header`, newline, sequence. Real files hold many records with lines
  wrapped at 60–80 columns, and the wrapping means you cannot treat one line as
  one sequence.
- `SeqIO` gives you a `SeqRecord` whose `.seq` is a `Seq` — string-like, but aware
  that it is biological.
- Counting is `collections.Counter(str(seq))`. `Bio.SeqUtils.ProtParam` will do
  this and much more, but here the point is to see the pieces.
