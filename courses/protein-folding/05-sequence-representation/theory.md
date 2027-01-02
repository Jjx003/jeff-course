## FASTA in thirty seconds

The universal text format for biological sequences. The whole grammar:

```text
>header line, free-form text after the >
SEQUENCE LINE 1
SEQUENCE LINE 2
>second record's header
ITS SEQUENCE
```

- Each record starts with `>`.
- The header is free-form. UniProt's convention is
  `>sp|ACCESSION|ENTRY_NAME Protein name OS=organism OX=taxid GN=gene PE=… SV=…`,
  with `sp` for reviewed SwissProt entries and `tr` for unreviewed TrEMBL ones.
- The sequence wraps across lines; concatenate them. Line breaks are not part of
  the sequence.
- Case is **not** changed on parse: Biopython keeps letters exactly as written,
  so a soft-masked `mkta` stays lower-case. Call `.upper()` yourself before
  counting or comparing.

UniProt, NCBI nr, BFD and MGnify all ship as one enormous gzipped FASTA. A single
file with hundreds of millions of records is routine, which is the main reason
nobody writes their own parser twice.

## SeqIO and SeqRecord

```python
from Bio import SeqIO

for record in SeqIO.parse('myfile.fasta', 'fasta'):
    print(record.id)           # first whitespace-separated token of the header
    print(record.description)  # the FULL header line, minus the leading '>'
    print(str(record.seq))     # the sequence as a plain string
    print(len(record.seq))
```

**Notation:** `record.description` is the entire header without the `>` — the id
is *included* in it, not stripped out. This surprises people who expect it to be
"the rest after the id". The exercise's expected output shows the full string, so
you can see it directly.

`record.seq` is a **`Seq`** object: string-like, sliceable, but aware it is
biological. Convert with `str()` when you want certainty about behaviour.

If the FASTA is a string rather than a file, wrap it:

```python
import io
from Bio import SeqIO
records = list(SeqIO.parse(io.StringIO(fasta_string), 'fasta'))
```

## Composition, two ways

The plain way:

```python
from collections import Counter
counts = Counter(str(record.seq))
counts['L']
```

The biology-aware way, once you want more than counts:

```python
from Bio.SeqUtils.ProtParam import ProteinAnalysis

pa = ProteinAnalysis(str(record.seq))
pa.get_amino_acids_percent()   # {'A': 0.078, 'C': 0.006, ...}
pa.molecular_weight()          # daltons
pa.isoelectric_point()         # pI
pa.aromaticity()               # fraction of F + Y + W
pa.gravy()                     # Grand Average of Hydropathy
```

The exercise sticks to `Counter` so the formatting requirements stay visible.

## GRAVY: hydrophobicity as one number

Module 1's hydrophobicity rule has a standard scalar summary, the **GRAVY**
score — the mean Kyte–Doolittle hydropathy over the chain:

$$\text{GRAVY} = \frac{1}{L} \sum_{i=1}^{L} \text{hydropathy}(x_i)$$

Positive means net hydrophobic, which is the signature of a membrane protein.
Negative means net hydrophilic; soluble globular proteins typically land between
$-0.5$ and $0$. Myoglobin comes out around $-0.4$.

The "hydrophobic fraction" the exercise computes is a cruder proxy — just the
share of residues in `{A, V, L, I, M, F, W}` — and 35–40 % is typical for a
soluble globular protein.

> **Intuition (why two measures of the same thing):** GRAVY weights each residue
> by *how* greasy it is, so one tryptophan and one isoleucine contribute
> differently. The set-membership fraction treats them alike. GRAVY is the better
> single number; the fraction is easier to reason about and easier to compute by
> hand, which is why both survive in the literature.

## Where FASTA stops being the right tool

- **Model inputs** are usually one sequence or a small batch, from a small file or
  a database query. FASTA is fine.
- **MSAs** are multi-record FASTA where every record has the same length, with
  gaps as `-`. Still fine, and module 7 uses exactly this.
- **Pretraining corpora** are millions to billions of records. At that scale
  nobody parses text: the data lives in HDF5, LMDB or Arrow/Parquet, and FASTA
  appears only at the edges.

Biopython is right for small and medium files and for one-off scripts. Past a few
gigabytes, reach for `pyfastx`, `seqkit`, or a binary loader.
