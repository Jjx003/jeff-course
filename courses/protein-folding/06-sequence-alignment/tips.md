## Hints

Use the modern API, `Bio.Align.PairwiseAligner`. `Bio.pairwise2` still works but
has been deprecated since Biopython 1.80.

```python
from Bio import Align
from Bio.Align import substitution_matrices

aligner = Align.PairwiseAligner()
aligner.mode = "global"
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score = -10     # never rely on the defaults; see the traps
aligner.extend_gap_score = -1

alignments = aligner.align(seq_a, seq_b)
best = alignments[0]

print(best)         # the multi-line alignment block
print(best.score)
```

### Computing identity

`.aligned` gives you `(start, end)` index ranges for each matched block, but it
is easier to walk the two gapped strings:

```python
aligned_a = str(best[0])     # Biopython >= 1.81: the aligned sequences, with '-'
aligned_b = str(best[1])

matches = sum(1 for a, b in zip(aligned_a, aligned_b) if a == b and a != "-")
total = len(aligned_a)
non_gap_columns = sum(1 for a, b in zip(aligned_a, aligned_b)
                      if a != "-" and b != "-")
```

Do not try to slice the sequences out of `str(best)` — that is a formatted
three-line block with labels and index columns, not two raw strings.

### Output format

```python
print("Aligning MB_fragment vs HBB_fragment")
print("Substitution matrix: BLOSUM62")
print("Mode: global")
print()
print("Alignment:")
print(best)
print(f"Score: {best.score:.1f}")
print(f"Identity: {matches}/{non_gap_columns} ({100*matches/non_gap_columns:.1f}%)")
print(f"Alignment length: {len(aligned_a)}")
```

## Traps

**Pitfall (gap-score defaults, and they moved):** through Biopython 1.85 both gap
scores defaulted to **0** — free gaps, which shreds an alignment into a mess of
dashes. From 1.86 the default is **−1**. Since `requirements.txt` pins
`biopython>=1.83` you cannot know which you get. Always set both explicitly.

**Pitfall (identity denominators vary):** identity over non-gap columns, over
alignment length including gaps, and over the shorter sequence are all in use and
give different answers. The expected output uses **non-gap columns**.

**Pitfall (many optimal alignments):** it is normal for `alignments` to contain
several entries with the same top score. Take `alignments[0]` and move on; if
that bothers you, it should — ties are one of the reasons two alignment tools can
disagree on a real dataset while both being correct.

**Pitfall (sequence types):** pass plain `str` to `aligner.align`, not `Seq`
objects, to avoid version-specific surprises.

## Things to try once it passes

1. Switch to `aligner.mode = "local"` and watch the unaligned ends get trimmed
   away.
2. Set both gap scores to `0` and look at the result. It fragments into nonsense
   as the solver inserts gaps wherever they are convenient. This is the best
   possible argument for why gap penalties exist, and it takes ten seconds.
3. Align the *full-length* myoglobin and haemoglobin β sequences rather than the
   fragments. They share roughly 25 % identity over the whole length — squarely in
   the twilight zone, and still unmistakably a family.
4. Throw BLOSUM62 away: set `aligner.match_score = 1` and
   `aligner.mismatch_score = -1` with no substitution matrix. That is essentially
   Levenshtein distance, and comparing the two alignments shows you exactly how
   much chemistry BLOSUM62 is smuggling in.

## Going deeper

- Needleman & Wunsch (1970) and Smith & Waterman (1981) are both short and both
  readable. The algorithms have not changed.
- Henikoff & Henikoff, *Amino acid substitution matrices from protein blocks*,
  PNAS 1992 — where BLOSUM comes from, and worth skimming for how modest the
  training data was.
- Rost, *Twilight zone of protein sequence alignments*, Protein Engineering 1999
  — [the twilight-zone paper](https://academic.oup.com/peds/article/12/2/85/1550637),
  and the source of the 20–35 % band.

Next: scale up from two sequences to a whole multiple alignment, and use
per-column entropy to surface the residues evolution refuses to touch.
