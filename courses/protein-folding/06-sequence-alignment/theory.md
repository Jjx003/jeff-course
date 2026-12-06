## What an alignment actually is

A pairwise alignment of `s` and `t` inserts gap symbols into both so that the two
rewritten strings have the same length and corresponding residues stack
vertically. That is all it is — a choice of where to put the dashes.

```text
s: M K T A Y G L S E R N
t: M - T A Y G L T E R N
```

Here `t` has a deletion at position 2 and a `S → T` substitution at position 8.
The alignment length is 11. **Identity** is counted over non-gap columns — there
are 10 of those, and 9 of them match, so 90 %.

**Pitfall:** the denominator matters and papers disagree about it. Identity over
non-gap columns, over the alignment length including gaps, and over the shorter
sequence's length are all in use, and they can differ by ten points or more on a
gappy alignment. The exercise uses non-gap columns; say which one you mean.

## BLOSUM62: not all mismatches are equal

Swapping one hydrophobic residue for another (`L → I`) barely disturbs a protein.
Swapping a positive for a negative (`K → D`) can destroy it. A **substitution
matrix** encodes that difference as numbers.

**BLOSUM62** — BLOcks SUbstitution Matrix, the 62 being the sequence-identity
threshold used to build it — is the canonical protein matrix. It is a
$20 \times 20$ table of log-odds scores:

$$S_{ab} = \frac{1}{\lambda} \log_2 \frac{P_{ab}}{f_a f_b}$$

$P_{ab}$ is how often $a$ and $b$ are seen aligned in trusted alignments of
moderately related proteins; $f_a$ and $f_b$ are the background frequencies.
Positive means "more often than chance would give you"; negative means "rarely
seen in related proteins".

![The full BLOSUM62 matrix rendered as a twenty-by-twenty grid of integers with the diagonal highlighted](https://commons.wikimedia.org/wiki/Special:Redirect/file/BLOSUM62.png)

*Image from Wikimedia Commons, Nothingserious, public domain.*

A few entries:

| | A | L | K | D |
|---|---|---|---|---|
| A | 4 | -1 | -1 | -2 |
| L | -1 | 4 | -2 | -4 |
| K | -1 | -2 | 5 | -1 |
| D | -2 | -4 | -1 | 6 |

A match scores its diagonal entry, 4 to 11. A mismatch between similar residues
is mildly negative. A mismatch between chemically opposite residues is strongly
negative.

> **Key idea:** BLOSUM62 is a *learned* model — estimated from data, not derived
> from chemistry. It just happens to have been learned in 1992, from a few
> thousand hand-curated alignments, with one shared table for all contexts. Keep
> that framing: when module 10 argues that an attention head is a
> context-dependent substitution matrix the model fits for itself, this is the
> thing it is replacing.

Biopython loads it with
`Bio.Align.substitution_matrices.load("BLOSUM62")`.

## Gap penalties

Inserting a gap costs score, and the standard **affine** scheme separates two
costs:

- **Gap open** — a fixed charge for starting a gap.
- **Gap extend** — a per-residue charge for continuing one.

Typical protein values are open $-10$ to $-12$ and extend $-1$ to $-2$. The
reason to separate them: real insertions and deletions happen in bursts, so one
contiguous gap of length $k$ should cost much less than $k$ separate single-residue
gaps. A linear penalty — one charge per gap position — makes a five-residue indel
five times as unlikely as a one-residue one, which does not match biology at all.

```python
from Bio import Align
from Bio.Align import substitution_matrices

aligner = Align.PairwiseAligner()
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score = -10
aligner.extend_gap_score = -1
```

**Pitfall (Biopython's defaults changed, and it will bite you):** through version
1.85 all gap scores defaulted to **0** — free gaps, which produces nonsense
alignments full of dashes. From **1.86** (October 2025) the default is **−1**.
This course's `requirements.txt` pins `biopython>=1.83`, which resolves to a
post-1.86 release today. Either way, always set the gap scores explicitly. The
exercise's graded output is unaffected only because the solution overrides them.

**Aside (on "BLAST-style" penalties):** −10/−1 is a common textbook pairing and
close to blastp's BLOSUM62 default of existence 11, extension 1, but it is not
literally BLAST's scheme — and Biopython's `open_gap_score` charges the *first
gap position* rather than adding a separate opening charge on top. Near enough for
this exercise; not a claim to repeat in a paper.

## Global versus local

**Global** — Needleman–Wunsch, 1970. Best alignment spanning the *entire* length
of both sequences. Right for homologous proteins of similar length.

**Local** — Smith–Waterman, 1981. Best-scoring *substring* alignment. Right for
finding a shared domain inside two otherwise unrelated proteins.

`aligner.mode = "global"` or `"local"`. For related, similar-length proteins
global is the default to reach for; BLAST uses a heuristic local search because
it is scanning a database of hundreds of millions of sequences and cannot afford
the full dynamic program.

## Edit distance: the same algorithm with the biology removed

Substitution-matrix alignment is the bioinformatics dialect of **edit distance**,
also called Levenshtein distance: the minimum number of insertions, deletions and
substitutions that turn one string into another.

$$
D[i, j] = \min \begin{cases}
D[i-1, j] + 1 & \text{(deletion)} \\
D[i, j-1] + 1 & \text{(insertion)} \\
D[i-1, j-1] + \mathbb{1}[s_i \neq t_j] & \text{(match or substitution)}
\end{cases}
$$

with $D[0, j] = j$ and $D[i, 0] = i$. Time $O(mn)$; space $O(mn)$, reducible to
$O(\min(m, n))$ with a rolling array if you only need the score and not the
traceback.

Needleman–Wunsch is this recurrence with the unit costs replaced: "+1 for
substitution" becomes "minus the BLOSUM62 score", "+1 for a gap" becomes the gap
penalty, and the `min` becomes a `max`. If you have written edit distance in an
interview, you have written protein alignment.

## The bridge to transformers

Worth planting the seed now, because module 10 is built on it.

Alignment asks: *given these two sequences, which positions correspond?* — and
answers with discrete operations and a fixed scoring table.

Attention asks: *for each position in this sequence, which other positions hold
information that belongs here?* — and answers with continuous, learned similarity
scores.

Both are similarity-mining algorithms over sequences, and in protein ML both
serve the same end: work out which residues in known related sequences should
inform a prediction about an unknown one. Alignment does it explicitly, with
database hits at inference time. Attention does it implicitly, with weights
learned from millions of pretraining sequences. Modules 17 and 23 are, in the
end, an argument about which of those is the better deal.

## Where pairwise alignment gives up

It works well above roughly 30 % identity. Below that the BLOSUM scores get
noisier than the conserved signal, and between about 20 % and 35 % — Rost's
**twilight zone** — pairwise alignment often misses real homology entirely. Below
20 %, the "midnight zone", it almost always does.

The fix is more sequences, not a better matrix: align many homologues at once and
look for consensus. That is module 7, and it is also, in a straight line, why
AlphaFold2 takes an MSA as input.
