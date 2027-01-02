## Tiered hints, one set per TODO

Open one level at a time. Each level gives away a little more than the last.

### TODO 1: create and configure the aligner

- **Level 1:** You need one object, `Align.PairwiseAligner()`, and then four
  attributes set on it: mode, substitution matrix, gap open, gap extend.
- **Level 2:** The attribute names are `mode`, `substitution_matrix`,
  `open_gap_score` and `extend_gap_score`. The matrix comes from
  `substitution_matrices.load("BLOSUM62")`. Gap scores are **negative** numbers.
- **Level 3:**

  ```python
  aligner = Align.PairwiseAligner()
  aligner.mode = "global"
  aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
  aligner.open_gap_score = -10
  aligner.extend_gap_score = -1
  ```

  Check: `print(aligner.substitution_matrix["W"]["W"])` should show `11.0`.

### TODO 2: align and keep the best

- **Level 1:** The aligner has a method that takes the two strings and returns
  all the top-scoring alignments. You want the first one.
- **Level 2:** `aligner.align(first, second)` returns a list-like object, and
  `[0]` picks its first item. Pass `MB_FRAGMENT` first, so it becomes the
  `target` row.
- **Level 3:**

  ```python
  alignments = aligner.align(MB_FRAGMENT, HBB_FRAGMENT)
  best = alignments[0]
  ```

  Check: `print(best.score)` should show `30.0`.

### TODO 3: matches, non-gap columns, length

- **Level 1:** Do what you did by hand for `A-C` / `AGC`: go column by column
  and count. `best[0]` is the top row and `best[1]` the bottom row, both plain
  strings.
- **Level 2:** `zip(best[0], best[1])` gives you one `(a, b)` pair per column.
  A column is non-gap if `a != "-" and b != "-"`. It is a match if, on top of
  that, `a == b`. The length is simply `len(best[0])`.
- **Level 3:**

  ```python
  row_a, row_b = best[0], best[1]
  matches = sum(1 for a, b in zip(row_a, row_b) if a == b and a != "-")
  non_gap_columns = sum(1 for a, b in zip(row_a, row_b) if a != "-" and b != "-")
  aln_length = len(row_a)
  ```

  Check on the toy rows first: for `"A-C"` and `"AGC"` you should get 2, 2, 3.
  On the real rows you should get 10, 30, 31. (Two gaps can never share a
  column, so checking `a != "-"` in the match test is enough.)

  If you prefer a plain loop to `sum(...)`:

  ```python
  matches = 0
  for a, b in zip(row_a, row_b):
      if a == b and a != "-":
          matches += 1
  ```

### TODO 4: print the results

- **Level 1:** The header lines are already in the starter. Add the alignment
  block, then three summary lines.
- **Level 2:** `print(best, end="")` prints the block without an extra blank
  line, because the block already ends with a newline. Use f-strings with `:.1f`
  for one decimal place. The percentage is `100 * matches / non_gap_columns`.
- **Level 3:**

  ```python
  print(best, end="")
  print(f"Score: {best.score:.1f}")
  print(f"Identity: {matches}/{non_gap_columns} ({100 * matches / non_gap_columns:.1f}%)")
  print(f"Alignment length: {aln_length}")
  ```

  Remove any check prints before you Submit.

## Traps

**Pitfall (gap defaults):** Biopython's default gap scores were `0` (free gaps)
through 1.85 and are `-1` in newer releases. `requirements.txt` allows any
version from 1.83 up, so set both gap scores explicitly. A score above 30 and a
block full of dashes means the gaps are not being charged.

**Pitfall (identity denominators):** non-gap columns (10/30 = 33.3%) and
alignment length (10/31 = 32.3%) give different numbers. The exercise uses
non-gap columns.

**Pitfall (ties):** `len(alignments)` is 1 for this pair with these settings,
but ties at the top score are common in general. `alignments[0]` is then one
correct answer among several, not *the* answer. Different tools may pick
different ones.

**Pitfall (the printed block is not the sequences):** do not try to cut the rows
out of `str(best)`. That is a formatted block with labels and numbers. Use
`best[0]` and `best[1]`.

**Pitfall (old API):** `Bio.pairwise2` still shows up in many tutorials, but it
is deprecated. Use `PairwiseAligner`.

## Things to try once it works

Change a setting, Run, look, then change it back before you Submit.

1. `aligner.mode = "local"` trims any unaligned ends. Compare the two blocks.
2. Set both gap scores to `0`. With free gaps the aligner scatters dashes
   wherever they buy a few points. This is why gap penalties exist.
3. Remove the matrix and use `aligner.match_score = 1`,
   `aligner.mismatch_score = -1`, `aligner.gap_score = -1` instead. This is
   close to edit distance. Compare the result with the BLOSUM62 alignment.
4. **A fairer significance check:** shuffle the letters of `HBB_FRAGMENT` (for
   example `"".join(random.sample(HBB_FRAGMENT, len(HBB_FRAGMENT)))`), align
   again, and note the score and identity. Repeat a few dozen times. When this
   lesson was checked, most shuffled copies scored between about 15% and 45%
   identity over their non-gap columns, a range that includes the real 33%.
   None came near a score of 30: the highest was under 20. The score carries
   more evidence than the identity does.

## Going deeper

- Needleman & Wunsch (1970) and Smith & Waterman (1981) are both short papers,
  and the algorithms in them have not changed.
- Gotoh (1982) gives the three-table method for affine gaps.
- Henikoff & Henikoff, *Amino acid substitution matrices from protein blocks*,
  PNAS 1992, is where BLOSUM comes from.
- Rost, *Twilight zone of protein sequence alignments*, Protein Engineering 1999:
  [the twilight-zone paper](https://academic.oup.com/peds/article/12/2/85/1550637).

Next: go from two sequences to many, and use per-column variation to find the
positions evolution keeps fixed.
