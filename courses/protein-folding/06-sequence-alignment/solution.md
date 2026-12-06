## Walkthrough

The solution is short — most of the cleverness lives in Biopython.

### Setting up the aligner

```python
aligner = Align.PairwiseAligner()
aligner.mode = "global"
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score = -10
aligner.extend_gap_score = -1
```

`PairwiseAligner` is the modern API (added in Biopython 1.72; `pairwise2`
is deprecated). Loading `BLOSUM62` as the substitution matrix
automatically gives you sensible diagonal scores for matches and reasonable
penalties for mismatches.

We **must** override the gap scores. Biopython's defaults are weak and they
moved: through 1.85 both `open_gap_score` and `extend_gap_score` were `0` —
*free gaps* — and from 1.86 (October 2025) the default is `-1`. With free gaps
the global aligner happily shatters the alignment into single-residue islands
separated by gap runs, inflating the score and identity but producing a nonsense
block. The values `-10` / `-1` are a common textbook pairing, close to but not
identical with BLAST's 11/1 default for BLOSUM62; with them this particular pair
has a single optimal alignment and the printed block is clean. Either way, set
them explicitly rather than relying on a default.

### Reading the alignment

```python
alignments = aligner.align(MB_FRAGMENT, HBB_FRAGMENT)
best = alignments[0]
```

`alignments` is a lazy iterator over *all* optimal alignments tied at
the top score. We just take the first.

`best[0]` and `best[1]` are the two aligned sequences as strings with
`-` for gaps. `len(best[0]) == len(best[1])` is always true after
alignment.

### Identity computation

Two denominators are common in the literature:

- **Identity over alignment length** — counts gap columns against you.
- **Identity over non-gap columns** — only positions where both
  sequences contributed a residue.

We use the second (more common when reporting "% identity" between
two sequences). The numerator is positions where both sides agree.

### Printing

`print(str(best), end="")` — the `Alignment` object's `str()` already
ends in a newline, so we suppress `print`'s extra one to avoid a blank
line before the score.

The numeric formatting `{best.score:.1f}` matches the expected output
to one decimal place.

## Reading the result

The two fragments share `10 / 30 ≈ 33 %` identity over the aligned
non-gap columns. That's within the "obviously related" range, which is
consistent with the biology — myoglobin and the hemoglobin beta chain
both come from the **globin family** and share a common ancestor that
existed roughly 600 million years ago.

Notice the **`WGKV`** motif near the middle of both sequences (columns
14–17 of the alignment, all four positions match). That tryptophan is
position **A12** — near the C-terminal end of the **A helix**, buried in
the hydrophobic core — and it is among the most conserved residues in the
whole globin family. Conserved motifs like this are the fingerprints
evolution leaves behind, and they are the signal MSA-based methods exploit
(next module).
