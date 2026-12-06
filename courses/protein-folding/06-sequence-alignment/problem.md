Myoglobin and the haemoglobin β chain are cousins. They both carry oxygen, they
both wrap a heme group in a bundle of helices, and they descend from the same
ancestral globin. Line their sequences up and you can see the family resemblance
directly — which is the oldest trick in computational biology and still the one
that everything else is built on.

## What to build

Align two short, real fragments with `Bio.Align.PairwiseAligner` under BLOSUM62,
and print:

1. The best-scoring **global alignment**.
2. The alignment **score**.
3. The **sequence identity** — the percentage of non-gap columns where both
   sequences carry the same residue.
4. The **alignment length**, gaps included.

```text
MB_fragment : MGLSDGEWQLVLNVWGKVEADIPGHGQEVL
HBB_fragment: VHLTPEEKSAVTALWGKVNVDEVGGEALGRL
```

![A multiple alignment of several haemoglobin-family sequences, with conserved columns highlighted](https://commons.wikimedia.org/wiki/Special:Redirect/file/Protein_alignment.svg)

*Image from Wikimedia Commons, Nothingserious, public domain.*

## The matrix you are filling in

Before you write the code, look at what `PairwiseAligner` is doing for you. It
builds a table with one row per residue of the first sequence and one column per
residue of the second, fills every cell with the best score of any alignment that
reaches it, and then walks backwards from the corner:

![Three panels. Left, the full Needleman-Wunsch score matrix for the two fragments as a blue heatmap with the traceback path drawn on it in red, mostly diagonal with one horizontal step. Top right, the resulting alignment with match and similarity markers between the rows. Bottom right, a bar chart of BLOSUM62 scores for six example substitutions, showing tryptophan-to-tryptophan worth eleven and tryptophan-to-aspartate worth minus four.](/courses/protein-folding/06-alignment-dp.svg)

Diagonal moves are aligned pairs. Horizontal and vertical moves are gaps. The
whole algorithm is that picture — fill the table once, read it backwards once,
$O(mn)$ both ways.

## Expected output

Use BLOSUM62 with affine gap penalties `open=-10`, `extend=-1`. With those
penalties there is a single optimal alignment for these fragments:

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

The exact textual layout of the alignment block comes from Biopython's
`print(alignment)` and shifts a little across versions, so this module has **no
auto-graded reference output** — Submit returns `pending` and you check the
numbers yourself:

- **Score** `30.0`
- **Identity** `10 / 30` non-gap columns, `33.3%`
- **Alignment length** `31`, including the one gap
- The `MB_fragment` row carries a single `-` absorbing the one-residue length
  difference

## What the alignment is telling you

Look at the middle of it: `WGKV` lines up exactly in both sequences. That is not
luck. Trp15–Gly16–Lys17 is one of the most conserved motifs in the entire globin
family — the tryptophan is residue **A12**, near the C-terminal end of the A
helix, and it is packed into the hydrophobic core where almost nothing else fits.

**Key idea:** 33 % identity over 30 residues is not much. Two random protein
sequences score around 5–10 % identity, so this is real signal, but it is the kind
of signal that a single pairwise comparison can barely distinguish from noise.
That is the entire motivation for module 7: use *many* homologues instead of one.

## What you should take away

- An **alignment** writes two sequences with `-` gaps inserted so that
  corresponding positions stack vertically.
- The **score** sums per-column substitution-matrix values and subtracts gap
  penalties.
- **Identity** is the headline number, and it is computed over non-gap columns.
- The classical algorithms are **Needleman–Wunsch** (global) and
  **Smith–Waterman** (local); `PairwiseAligner` does both via `aligner.mode`.
- Alignment is the discrete ancestor of the continuous, learned "fuzzy matching"
  that transformer attention performs. Module 10 makes that connection precisely,
  and it is the single most useful bridge in this course.
