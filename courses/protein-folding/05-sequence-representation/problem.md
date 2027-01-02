Four modules of biology; now some code. This one is deliberately easy — it exists
so that the tools are in your hands before the ideas get hard.

> **Before you start:** you need the one-letter codes and the hydrophobic set
> `A V L I M F W` from *Amino acids: the alphabet of life*, plus Python strings,
> dicts, f-strings and `collections.Counter`. Biopython is installed from this
> module's `requirements.txt`; no other tools are needed.

## FASTA by hand, before the tool

FASTA is plain text. A line starting with `>` begins a new record and holds its
header; every following line, until the next `>`, is a piece of that record's
sequence. Here are two tiny records, the second wrapped over two lines:

```text
>pep1 toy peptide
MKTAYG
>pep2 another toy
LSERN
ACDW
```

Read by hand, that is `pep1 -> "MKTAYG"` and `pep2 -> "LSERNACDW"` (the wrapped
lines are joined; a line break is never part of a sequence). In plain Python:

```python
text = ">pep1 toy peptide\nMKTAYG\n>pep2 another toy\nLSERN\nACDW\n"
seqs, name = {}, None
for line in text.splitlines():
    if line.startswith(">"):
        name = line[1:].split()[0]      # 'pep1', 'pep2'
        seqs[name] = ""
    elif line.strip():
        seqs[name] += line.strip()

seqs["pep2"]        # 'LSERNACDW'
seqs["pep2"][0]     # 'L'  -- Python index 0 ...
len(seqs["pep2"])   # 9
```

**Pitfall (two numbering systems):** biologists number residues from **1**;
Python indexes from **0**. "Residue 3 of pep2" is `E`, which is `seqs["pep2"][2]`.
Residues 2–4 are the slice `[1:4]`, `'SER'`.

That loop is what a FASTA parser does. Real files add edge cases (blank lines,
odd headers, gigabytes of records), so for the exercise use Biopython, which
hands you the same pieces: `record.id` is `pep1`, `record.description` is
`pep1 toy peptide`, and `str(record.seq)` is the joined sequence. The letters
come through **exactly as written**, case included.

## What to build

Parse the FASTA below for **human myoglobin** and print a composition summary:

1. The UniProt header line, minus the leading `>`.
2. The sequence length.
3. The **count** and **percentage** of each of the 20 standard amino acids,
   alphabetically by one-letter code, percentages to one decimal place.
4. The most frequent amino acid, with its count.
5. The fraction of **hydrophobic** residues (`A V L I M F W`), as a percentage to
   one decimal place.

Use **Biopython** (`from Bio import SeqIO`) for the parsing. Do not hand in your
own FASTA parser — the loop above is for understanding; the point of the exercise
is using the standard tool.

Count on an upper-cased copy, `Counter(str(record.seq).upper())`. The starter's
`TODO 3` comment shows the count without `.upper()`; this input is already
upper-case, so both print the same, but upper-casing is the habit that survives
files with lower-case (soft-masked) letters. Percentages divide by the sequence
length.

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
*Amino acids: the alphabet of life* showing up as a summary statistic.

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
- Residue numbers start at 1; Python indices start at 0.
- Parsers keep letter case as written; normalise with `.upper()` before counting.
- `SeqIO` gives you a `SeqRecord` whose `.seq` is a `Seq` — string-like, but aware
  that it is biological.
- Counting is `collections.Counter(str(seq))`. `Bio.SeqUtils.ProtParam` will do
  this and much more, but here the point is to see the pieces.
