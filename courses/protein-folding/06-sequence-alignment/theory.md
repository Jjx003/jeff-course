This page shows what happens inside `PairwiseAligner`, worked by hand on the toy
strings from the Problem tab. You do not need to implement any of it for the
exercise.

## The rule we use throughout

```text
s = AC     (rows of the table)
t = AGC    (columns of the table)

match +2    mismatch -1    gap -2 (linear: every '-' costs the same)
```

## The idea: solve small prefixes first

Listing every alignment is hopeless for long strings. **Dynamic programming**
avoids it by asking a smaller question first: *what is the best score for
aligning the first `i` letters of `s` with the first `j` letters of `t`?* Call
that number `F[i][j]`.

Any alignment of those two prefixes has to end with one of three columns:

| Last column | Meaning | Score |
|---|---|---|
| `s[i-1]` over `t[j-1]` | pair the two last letters | `F[i-1][j-1]` + match or mismatch |
| `s[i-1]` over `-` | last letter of `s` against a gap | `F[i-1][j]` + gap |
| `-` over `t[j-1]` | gap against last letter of `t` | `F[i][j-1]` + gap |

The table counts letters; Python indexes from zero. Row 2 includes two letters of `AC`, so the last letter is `s[1]`, or `C`. Row 0 contains no letters at all.

So each cell is the **maximum of three candidates**, and each candidate uses a
cell that has already been filled:

$$
F[i][j] = \max\begin{cases}
F[i-1][j-1] + \text{score}(s_i, t_j) & \text{diagonal } \nwarrow\\
F[i-1][j] + \text{gap} & \text{from above } \uparrow\\
F[i][j-1] + \text{gap} & \text{from the left } \leftarrow
\end{cases}
$$

(Here `s_i` means the i-th letter counting from 1. In Python that is `s[i-1]`.)

**Boundaries.** Row 0 and column 0 stand for an *empty* prefix. Aligning `j`
letters of `t` against nothing needs `j` gaps, so `F[0][j] = -2j`. Likewise
`F[i][0] = -2i`, and `F[0][0] = 0`.

## The complete table

Each cell shows its score and the arrow for the candidate that won.
`ε` marks the empty prefix.

| | ε (j=0) | A (j=1) | G (j=2) | C (j=3) |
|---|---|---|---|---|
| **ε (i=0)** | 0 | −2 ← | −4 ← | −6 ← |
| **A (i=1)** | −2 ↑ | 2 ↖ | 0 ← | −2 ← |
| **C (i=2)** | −4 ↑ | 0 ↑ | 1 ↖ | 2 ↖ |

The bottom-right cell, `F[2][3] = 2`, is the best global score. It matches the
hand-scored Alignment 1 from the Problem tab.

### One cell, step by step: `F[2][2]` (`C` of s against `G` of t)

| Candidate | Calculation | Value |
|---|---|---|
| diagonal ↖, pair `C` with `G` (mismatch) | `F[1][1] + (−1)` = 2 − 1 | **1** |
| from above ↑, `C` against `-` | `F[1][2] + (−2)` = 0 − 2 | −2 |
| from the left ←, `-` against `G` | `F[2][1] + (−2)` = 0 − 2 | −2 |

The maximum is 1, from the diagonal, so the cell holds `1 ↖`. Every other cell is
filled the same way. Try `F[1][2]` yourself: the candidates are −3 (↖, `A` vs
`G`), −6 (↑) and 0 (←), so the cell holds `0 ←`.

## Traceback: reading the alignment out

Start at the bottom-right corner and follow the arrows back to `F[0][0]`. Each
step produces one column, read from right to left:

| Step | From cell | Arrow | Column produced | Column score |
|---|---|---|---|---|
| 1 | `F[2][3]` = 2 | ↖ | `C` over `C` | +2 |
| 2 | `F[1][2]` = 0 | ← | `-` over `G` | −2 |
| 3 | `F[1][1]` = 2 | ↖ | `A` over `A` | +2 |
| | `F[0][0]` = 0 | stop | | |

Reverse the columns to get the alignment:

```text
A - C
A G C      score = 2 - 2 + 2 = 2
```

Each arrow step changes the score by exactly that column's value, which is why
the column scores add up to the corner value. If two candidates had tied in some
cell, either arrow would give a different alignment with the *same* score. That
is where multiple optimal alignments come from. Here every cell on the path had a
single winner, so this alignment is the only optimum.

## Optional: the same thing in plain Python

You do not need this for the exercise. It reproduces the table and traceback
above:

```python
def nw_table(s, t, match=2, mismatch=-1, gap=-2):
    """Fill the global-alignment score table F for strings s and t."""
    F = [[0] * (len(t) + 1) for _ in range(len(s) + 1)]
    for i in range(1, len(s) + 1):        # first column: s against gaps
        F[i][0] = i * gap
    for j in range(1, len(t) + 1):        # first row: gaps against t
        F[0][j] = j * gap
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            pair = match if s[i - 1] == t[j - 1] else mismatch
            F[i][j] = max(F[i - 1][j - 1] + pair,   # diagonal: pair s[i-1] with t[j-1]
                          F[i - 1][j] + gap,        # from above: s[i-1] against '-'
                          F[i][j - 1] + gap)        # from the left: '-' against t[j-1]
    return F


def traceback(F, s, t, match=2, mismatch=-1, gap=-2):
    """Walk back from the bottom-right corner and rebuild one best alignment."""
    i, j = len(s), len(t)
    top, bottom = [], []  # traceback visits the last column first
    while i > 0 or j > 0:
        pair = match if i > 0 and j > 0 and s[i - 1] == t[j - 1] else mismatch
        if i > 0 and j > 0 and F[i][j] == F[i - 1][j - 1] + pair:
            top.append(s[i - 1])
            bottom.append(t[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and F[i][j] == F[i - 1][j] + gap:
            top.append(s[i - 1])
            bottom.append("-")
            i -= 1
        else:
            top.append("-")
            bottom.append(t[j - 1])
            j -= 1
    return "".join(reversed(top)), "".join(reversed(bottom))


F = nw_table("AC", "AGC")
for row in F:
    print(row)
print(traceback(F, "AC", "AGC"))
print("score:", F[-1][-1])
```

```text
[0, -2, -4, -6]
[-2, 2, 0, -2]
[-4, 0, 1, 2]
('A-C', 'AGC')
score: 2
```

This is **Needleman–Wunsch** (1970) with a linear gap penalty and a fixed
match/mismatch score. Use it only on toy strings. For real work, use the library.

## Edit distance: same table, minimise a count

Edit distance `D[i][j]` is the fewest inserts, deletes and substitutions that
turn the first `i` letters of `s` into the first `j` letters of `t`:

$$
D[i][j] = \min\begin{cases}
D[i-1][j-1] + [s_i \neq t_j] & \text{keep or substitute}\\
D[i-1][j] + 1 & \text{delete } s_i\\
D[i][j-1] + 1 & \text{insert } t_j
\end{cases}
\qquad D[0][j] = j,\; D[i][0] = i
$$

(`[s_i ≠ t_j]` is 1 if the letters differ and 0 if they match.) For `AC` vs
`AGC`:

| | ε | A | G | C |
|---|---|---|---|---|
| **ε** | 0 | 1 | 2 | 3 |
| **A** | 1 | 0 | 1 | 2 |
| **C** | 2 | 1 | 1 | **1** |

The distance is 1: insert `G`. The table has the same shape as before, but it
uses `min` over costs instead of `max` over scores. With match 0, mismatch −1
and gap −1, the best global alignment score is exactly minus the edit distance.
BLOSUM62 with affine gaps keeps the table idea but changes the scoring.

## Global vs local (Smith–Waterman)

**Local** alignment (Smith & Waterman, 1981) makes three changes:

1. Fill the first row and first column with zeros. Skipping a prefix is free.
2. Add a fourth candidate, **0**, to the `max`. A cell can never go negative:
   "start a fresh alignment here" is always allowed.
3. Start the traceback at the **highest cell anywhere** in the table, and stop
   when you reach a 0.

With the same +2/−1/−2 rule, `TTAC` vs `AC` scores 0 globally (`--AC`, paying
for the overhang) but 4 locally (`AC` over `AC`, with `TT` left out). In
Biopython the only change is `aligner.mode = "local"`.

## Substitution matrices: BLOSUM62

A substitution matrix replaces the fixed +2/−1 with a score for every pair of
letters. **BLOSUM62** (Henikoff & Henikoff, 1992) was estimated from blocks of
aligned, related protein segments. The "62" is the identity level at which
near-duplicate sequences were grouped together, so that they would not dominate
the counts. Each entry is a rounded **log-odds** score in half-bit units:

$$
S_{ab} = \operatorname{round}\!\left(2 \log_2 \frac{p_{ab}}{f_a f_b}\right)
$$

`p_ab` is how often `a` and `b` appeared aligned in those blocks, and
`f_a f_b` is how often they would pair up by chance. A positive score means the
pair appears more often than chance, and a negative score means less often.

| | A | L | K | D |
|---|---|---|---|---|
| **A** | 4 | −1 | −1 | −2 |
| **L** | −1 | 4 | −2 | −4 |
| **K** | −1 | −2 | 5 | −1 |
| **D** | −2 | −4 | −1 | 6 |

Identical pairs (the diagonal) score between 4 and 11 (`W`/`W` = 11), because
matching a rare residue is stronger evidence than matching a common one.

![The full BLOSUM62 matrix rendered as a twenty-by-twenty grid of integers with the diagonal highlighted](https://commons.wikimedia.org/wiki/Special:Redirect/file/BLOSUM62.png)

*Image from Wikimedia Commons, Nothingserious, public domain.*

> **Key idea:** BLOSUM62 is a model *estimated from data*, with one fixed table
> for every position in every protein. Keep that in mind for module 10, which
> describes an attention head as something like a substitution score the model
> learns for itself, one that can depend on context.

Using the matrix does not change the table-filling procedure. Only the
`score(s_i, t_j)` lookup changes.

## Affine gaps

With a linear penalty, a run of `k` gaps costs `k × gap`. An **affine** penalty
charges a larger amount to open the run and a smaller amount for each extra
position. In Biopython's convention, a run of length `k` scores

```text
open + (k - 1) * extend        with open = -10, extend = -1:
k = 1 -> -10     k = 2 -> -11     k = 3 -> -12
```

(BLAST states its penalties differently, as "existence + k × extension", so a
BLAST setting of 11/1 is not the same as Biopython's −10/−1. Check the
convention before copying numbers between tools.)

One table is no longer enough. The best score now depends on whether the
previous column was already inside a gap. Gotoh's method (1982) keeps **three**
tables: one for alignments ending in a pair, one for alignments ending in a gap
in `s`, and one for alignments ending in a gap in `t`. Each cell is still a
`max` over a few earlier cells.

## Cost

For lengths `m` and `n`, the table has `(m + 1)(n + 1)` cells and each cell
takes a fixed amount of work, so:

- **Filling the table:** `O(mn)` for linear and affine gaps alike. Doubling both lengths roughly quadruples the work. Tracking affine gaps adds work per cell.
- **Traceback:** `O(m + n)`. Each step consumes at least one letter, so you walk at most `m + n` steps. We append to lists and reverse once to avoid repeatedly copying the whole string.
- **Memory:** `O(mn)` if you store the whole table for traceback. If you only
  need the score, keeping two rows at a time gives `O(min(m, n))`.
  Hirschberg's method recovers the alignment itself in linear memory, at roughly
  twice the time.

The 30 × 31 exercise is about a thousand cells, which is trivial. Searching a
database of millions of proteins this way is not, which is why BLAST uses fast
heuristics instead of the full table.

## When pairwise identity is misleading

- **It depends on length.** Rost (1999) showed that how much identity you need
  before you can trust a homology call depends strongly on how many columns are
  aligned. For long alignments, roughly 20–35% identity is the **twilight
  zone**, where real relatives and chance look alike. For short alignments like
  this 30-column one, the required identity is much higher.
- **The aligner chooses the columns.** Because it places the gaps to maximise
  the score, even unrelated or shuffled sequences get some identical columns.
  Identity over non-gap columns can look respectable for pure noise.
- **Ties exist.** Several alignments can share the top score. Two correct tools
  can then print different alignments, and neither is wrong.

The fix is more evidence: score-based significance against shuffled or random
sequences, longer sequences, structure, and above all **many related sequences
at once**. That is module 7, and it leads directly to why AlphaFold2 takes a
multiple sequence alignment as input.

## The bridge to transformers

Alignment answers *which positions in these two sequences correspond?* with
discrete choices and a fixed scoring table. Attention answers *which other
positions hold information relevant to this one?* with continuous scores that
the model learns. Module 10 makes this comparison precisely.
