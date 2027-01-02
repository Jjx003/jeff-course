## Walkthrough

The solution is short, because Biopython does the dynamic programming. Each part
below matches a TODO.

### TODO 1: setting up the aligner

```python
aligner = Align.PairwiseAligner()
aligner.mode = "global"
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score = -10
aligner.extend_gap_score = -1
```

`PairwiseAligner` is the current API. `Bio.pairwise2` is deprecated. Once
BLOSUM62 is loaded, every paired column is scored by looking up its two letters
in the matrix, so `W`/`W` scores 11 and `W`/`D` scores −4.

The gap scores **must** be set. Biopython's defaults have changed between
versions (`0`, meaning free gaps, through 1.85, and `-1` in newer releases), and
neither matches this exercise. With free gaps the global aligner breaks the
alignment into islands separated by dashes. Under Biopython's convention a gap
run of length *k* scores `open + (k − 1) × extend`, so the single one-residue gap
here costs −10.

### TODO 2: reading the alignment

```python
alignments = aligner.align(MB_FRAGMENT, HBB_FRAGMENT)
best = alignments[0]
```

`alignments` holds every alignment tied at the top score. For this pair and
these settings there is exactly one (`len(alignments) == 1`), but ties are
common in general, and then `[0]` is just one valid choice.

`best[0]` and `best[1]` are the two rows as strings, with `-` for gaps, and they
always have the same length.

### TODO 3: identity

```python
row_a, row_b = best[0], best[1]
matches = sum(1 for a, b in zip(row_a, row_b) if a == b and a != "-")
non_gap_columns = sum(1 for a, b in zip(row_a, row_b) if a != "-" and b != "-")
aln_length = len(row_a)
```

This is the same column-by-column count as the hand example `A-C` / `AGC`. The
denominator is the number of **non-gap columns** (30). Dividing by the alignment
length (31) would give 32.3% instead of 33.3%. Neither convention is wrong, but
you should say which one you used.

A useful cross-check: the BLOSUM62 scores of the 30 paired columns add up to 40,
and the one gap costs −10, so the total is 30, matching `best.score`.

### TODO 4: printing

`print(best, end="")`: the alignment block's text already ends with a newline,
so `end=""` avoids a blank line before the score. `{best.score:.1f}` prints one
decimal place.

## Reading the result

The fragments share 10/30 ≈ 33% identity over non-gap columns. The identical
`WGKV` at alignment columns 15–18 (counting from 1) includes the tryptophan at
helix position A12, which is conserved across many vertebrate globins. It is
reassuring that the aligner lined it up.

The identity figure alone would not prove these fragments are related. Over only
30 columns, and with the aligner free to place gaps, shuffled sequences can
reach similar identity values. What stands out is the **score**: shuffled
controls score far below 30. The relationship between myoglobin and haemoglobin
is well established from full-length sequences and structures. Module 7 shows
how many related sequences at once give a much stronger signal than any single
pair.
