Compare `AC` with `AGC`. The second string has an extra `G`. If you compare the first two letters of each string, it looks as if `C` changed to `G`. But the `C` is still there, just one place farther along. **How can we show that in a comparison?**

You do **not** need any biology beyond "a protein sequence is a string of
letters", and you do **not** have to write the alignment algorithm yourself.
The plan:

1. Learn what an alignment is on two made-up strings, `AC` and `AGC`, and
   score one by hand.
2. Meet the four ideas that are easy to mix up: edit distance, global vs local,
   substitution matrices, and linear vs affine gaps.
3. Use Biopython's `PairwiseAligner` on the two real fragments, checking each
   value as you go.

The Theory tab shows the table the library fills in, worked by hand on the same
toy strings. It is worth reading, but you do not need it to finish the exercise.

## Part 1: what an alignment is

Take two short strings:

```python
s = "AC"
t = "AGC"
```

An **alignment** writes them one above the other and may insert the gap
character `-` so that both rows end up the same length. Each vertical pair is a
**column**. A `-` means "nothing here": this letter has no partner in the other
string. You can also read a gap as an insertion in one string or a deletion from
the other, and the alignment does not say which.

Here are two of the possible alignments:

```text
Alignment 1        Alignment 2
  A - C              A C -
  A G C              A G C
```

Both are legal: same letters, same order, with gaps added. Which one is better?
To answer that you need a **scoring rule**. Start with a simple one:

| Column type | Example | Score |
|---|---|---|
| match (same letter) | `A` over `A` | +2 |
| mismatch (different letters) | `C` over `G` | −1 |
| gap (a letter against `-`) | `-` over `G` | −2 |

Try scoring Alignment 1 first. The `A` pair earns 2, the gap costs 2, and the `C` pair earns 2. That gives **2 − 2 + 2 = 2**. What happens if you move the gap to the end?

<details>
<summary>Check your score for Alignment 2</summary>

| | Column 1 | Column 2 | Column 3 | Total |
|---|---|---|---|---|
| Alignment 1 | `A/A` +2 | `-/G` −2 | `C/C` +2 | **+2** |
| Alignment 2 | `A/A` +2 | `C/G` −1 | `-/C` −2 | **−1** |

The last gap now costs the same, but `C/G` scores −1 instead of the +2 for `C/C`. That single change costs three points.

</details>

Alignment 1 wins under this rule. An aligner looks for the **highest total score**, not just the most matches.

Two more numbers describe an alignment:

- **Alignment length** is the number of columns, gaps included. It is 3 for
  both alignments above.
- **Identity** is the fraction of columns where the letters are the same. This
  lesson divides by the **non-gap columns**, meaning the columns where neither
  row has `-`.
  - Alignment 1: the non-gap columns are `A/A` and `C/C`. Both match, so 2/2 =
    100%.
  - Alignment 2: the non-gap columns are `A/A` and `C/G`. One matches, so
    1/2 = 50%.

**Pitfall:** the denominator matters. Divide by the alignment length instead and
Alignment 1 becomes 2/3 = 67%. Published tools use several conventions, so always
say which one you used. This exercise uses non-gap columns.

## Part 2: four ideas to keep separate

**Edit distance** (also called Levenshtein distance) counts the *fewest* edits
(insert a letter, delete a letter, or change a letter) that turn one string into
the other. `AC` → `AGC` takes one edit (insert `G`), so the distance is 1. Edit
distance is a count to **minimise**. An alignment score is a total to
**maximise**, and it can give different kinds of change different weights. The two
ideas use the same table-filling method, shown in Theory.

**Global vs local.** A **global** alignment covers both strings from the first
letter to the last. A **local** alignment finds the best-matching *piece* of each
string and ignores the rest. With the rule above, `TTAC` vs `AC`:

```text
global (score 0)        local (score 4)
  T T A C                 A C
  - - A C                 A C
```

The global alignment must pay −2 twice for the `TT` overhang. The local one just
leaves it out. This exercise uses **global**, because the two fragments are about
the same length and cover the same stretch of protein.

**Substitution matrix lookup.** The +2/−1 rule treats every mismatch the same.
Real amino acids are not like that: some swaps barely change a protein, others
break it. A **substitution matrix** is a table with a score for every pair of
letters, and the aligner *looks up* each column's score. In **BLOSUM62**, the
matrix used here:

| Pair | BLOSUM62 score | Plain meaning |
|---|---|---|
| `W` over `W` | +11 | same rare residue: strong evidence |
| `A` over `A` | +4 | same common residue: weaker evidence |
| `A` over `L` | −1 | mildly unusual swap |
| `W` over `D` | −4 | very unusual swap |

So in a protein alignment, "score a column" means "look up the pair in
BLOSUM62". Gap columns do not come from the matrix. They have their own penalty.

**Linear vs affine gaps.** The −2-per-gap rule above is a **linear** penalty:
every `-` costs the same. In real proteins, one insertion event often adds
several residues at once, so a run of gaps should cost less than the same number
of scattered gaps. An **affine** penalty has two parts: a big cost to *open* a
gap and a small cost to *extend* it. In Biopython, a gap run of length *k*
scores `open + (k − 1) × extend`. With the settings in this exercise,
`open = −10` and `extend = −1`:

| Gaps | Linear (−2 each) | Affine (open −10, extend −1) |
|---|---|---|
| one run of 3, `---` | −6 | −10 −1 −1 = **−12** |
| three separate single gaps | −6 | −10 −10 −10 = **−30** |

A linear penalty cannot tell those two cases apart. An affine penalty prefers
the single run.

### Why use a library?

With `AC` and `AGC` it’s easy to compare a few possibilities. For the 30- and 31-letter strings below there are far too many to list. Instead, the library remembers the best scores for shorter pieces and reuses them. This is called **dynamic programming**. The table has `31 × 32` cells because each string also has an empty starting position. Affine gaps need extra bookkeeping (see Theory).
Biopython's `PairwiseAligner` does this correctly and quickly, and it handles the
matrix lookup, gap bookkeeping, tie handling and printing for you. Your job is
to **configure it correctly and read its answer**.

## Part 3: the exercise

Now compare short pieces of two related oxygen-binding proteins, myoglobin and the haemoglobin β chain. The fragments are already in the starter as constants:

```python
MB_FRAGMENT = "MGLSDGEWQLVLNVWGKVEADIPGHGQEVL"   # 30 letters
HBB_FRAGMENT = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRL"  # 31 letters
```

Settings: **global** mode, **BLOSUM62**, gap open **−10**, gap extend **−1**.

### The API, one piece at a time

Each line below matches a TODO in the starter. After each one there is a
**check**: a temporary `print` you can add, then Run, to confirm the value
before moving on. Remove the check prints before you Submit, so your output
matches the expected output.

### TODO 1 · Set the scoring rules

Use the table for paired letters and the two gap costs for runs of dashes. Try setting the four attributes in the starter before looking at the syntax.

<details>
<summary>Show the Biopython setup</summary>

```python
aligner = Align.PairwiseAligner()
aligner.mode = "global"
scores = substitution_matrices.load("BLOSUM62")
aligner.substitution_matrix = scores
aligner.open_gap_score = -10
aligner.extend_gap_score = -1
```

</details>

`Align` and `substitution_matrices` are already imported at the top of the
starter. Check: `print(aligner.substitution_matrix["W"]["W"])` should show
`11.0`. `print(aligner)` lists every setting. It shows separate gap lines for
gaps inside the sequence and at either end, and every `open` line should read
`-10` and every `extend` line `-1`. The last line should say `mode: global`.

**Pitfall:** set both gap scores every time. Biopython's defaults have changed
between versions. Through 1.85 they were `0` (free gaps), and newer releases use
`-1`. Neither default is what this exercise asks for.

### TODO 2 · Get one best alignment

```python
alignments = aligner.align(MB_FRAGMENT, HBB_FRAGMENT)   # every alignment tied for the top score
best = alignments[0]                                    # the first one
```

The first string is called the **target** and the second the **query**. Those
are the labels Biopython prints. Checks: `print(best.score)` should show `30.0`.
`print(len(alignments))` shows `1`, so with *these* settings the best alignment
is unique. That is not guaranteed in general: ties are common, and then
`alignments[0]` is one valid choice among several.

### TODO 3 · Count the columns

`best[0]` and `best[1]` are the two rows
of the alignment as plain strings, with `-` in the gaps. They are always the
same length, so you can walk them in step with `zip`, exactly as you did by hand
in Part 1:

```python
row_a = best[0]            # 'MGLSDGEWQLVLNVWGKVEAD-IPGHGQEVL'
row_b = best[1]
```

- `matches`: columns where the two letters are equal and not `-`.
- `non_gap_columns`: columns where neither letter is `-`.
- `aln_length`: the number of columns, which is `len(row_a)`.

Checks: try your counting code on the toy rows first, `"A-C"` and `"AGC"`, where
the answers are 2, 2 and 3. Then on the real rows, print
`matches, non_gap_columns, aln_length` and expect `10 30 31`.

**Try it before moving on:** What counts should `"AC-"` and `"AGC"` give? Predict, then run your loop on these rows. Switch back to `best` before printing the summary.

<details>
<summary>Check your counts and the real alignment score</summary>

You should see `1 2 3`: only the first column matches, the second differs, and the last has a gap.

Optional check on the score: add up BLOSUM62 for every non-gap column and you get
`40.0`. The one single-residue gap costs −10, and 40 − 10 = 30, which is exactly
`best.score`. That is the same hand scoring as Part 1, with the matrix lookup in
place of +2/−1.

</details>

### TODO 4 · Print and interpret the result

The five header lines are already in the starter. Then:

```python
print(best, end="")   # the alignment block; it already ends with a newline
print(f"Score: {best.score:.1f}")
```

followed by the `Identity` and `Alignment length` lines in the format below.
`{x:.1f}` means "one digit after the decimal point".

### Reading the printed block

```text
target            0 MGLSDGEWQLVLNVWGKVEAD-IPGHGQEVL 30
                  0 ..|...|...|...||||..|-..|.....| 31
query             0 VHLTPEEKSAVTALWGKVNVDEVGGEALGRL 31
```

- The middle row marks each column: `|` for identical letters, `.` for
  different letters, and `-` for a gap.
- On the target and query rows, the numbers are positions in that sequence,
  counted from 0: the row starts at 0 and stops just before 30 (or 31).
  On the middle row they count alignment columns: 31 in total.
- The single `-` in the top row absorbs the one-letter difference in length.

## Expected output

```text
Aligning MB_fragment vs HBB_fragment
Substitution matrix: BLOSUM62
Mode: global

Alignment:
target            0 MGLSDGEWQLVLNVWGKVEAD-IPGHGQEVL 30
                  0 ..|...|...|...||||..|-..|.....| 31
query             0 VHLTPEEKSAVTALWGKVNVDEVGGEALGRL 31
Score: 30.0
Identity: 10/30 (33.3%)
Alignment length: 31
```

Biopython versions can format this block differently. After Submit, **Result** says **Not automatically graded**. Open **Output** and check these four things yourself:

- **Score** `30.0`
- **Identity** `10/30`, `33.3%` (non-gap columns as the denominator)
- **Alignment length** `31`
- The `MB_fragment` row has exactly one `-`

If your score is higher than 30 and the block is full of dashes, your gap scores
are not being set (see the TODO 1 pitfall).

<details>
<summary>Optional: see the full alignment table and how to read it</summary>

`PairwiseAligner` filled a score table with one row per letter of the first
sequence and one column per letter of the second. Each cell holds the best score
of any alignment of the two prefixes that end there. Then it walked back from
the bottom-right corner to recover the alignment:

![Three panels. Left, the full Needleman-Wunsch score matrix for the two fragments as a blue heatmap with the traceback path drawn on it in red, mostly diagonal with one horizontal step. Top right, the resulting alignment with match and similarity markers between the rows. Bottom right, a bar chart of BLOSUM62 scores for six example substitutions, showing tryptophan-to-tryptophan worth eleven and tryptophan-to-aspartate worth minus four.](/courses/protein-folding/06-alignment-dp.svg)

Diagonal steps are paired letters, and a sideways or downward step is a gap.
Filling the table takes time proportional to its size, `O(mn)` for lengths `m`
and `n`. The Theory tab works through the same process cell by cell on
`AC` vs `AGC`.

![A multiple alignment of several haemoglobin-family sequences, with conserved columns highlighted](https://commons.wikimedia.org/wiki/Special:Redirect/file/Protein_alignment.svg)

*Image from Wikimedia Commons, Nothingserious, public domain.*

</details>

## What the result tells you, and what it does not

Look at alignment columns 15–18 (counting from 1): `WGKV` is identical in both
fragments. The `W` is the tryptophan at helix position **A12**, near the end of
the first helix (the A helix), packed into the protein's interior. It is
conserved across many vertebrate globins, and finding it lined up is a nice
sanity check that the aligner matched corresponding positions.

**Key idea:** 33% identity over 30 columns is weak evidence on its own. An
aligner is *free to choose* where the gaps go, so even scrambled sequences can
reach similar identity values over their non-gap columns. You know these two
proteins are related from other evidence (full-length sequences and 3D
structures), not from this one short comparison. Comparing the **score** with
scores for shuffled sequences is a fairer test (see Tips), and using many
related sequences at once is better still. That is module 7.

## What you should take away

- An **alignment** inserts `-` gaps so that corresponding letters stack in
  columns. The **score** adds up the column scores, and the aligner returns the
  highest-scoring alignment.
- **Identity** counts identical columns. Always say what you divided by.
- **Edit distance** minimises a count of edits. An **alignment score** maximises
  weighted rewards and penalties.
- **Global** covers both sequences end to end (Needleman–Wunsch). **Local**
  keeps only the best-matching piece (Smith–Waterman). `aligner.mode` switches
  between them.
- **BLOSUM62** gives each column a score that depends on which two letters are
  in it. **Affine** gaps charge more to open a gap than to extend one.
- Alignment is a fixed, hand-built way of deciding which positions correspond.
  Module 10 compares it with the learned, "fuzzy" version that transformer
  attention performs.
