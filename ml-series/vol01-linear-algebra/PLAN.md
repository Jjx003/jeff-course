# Volume 1 — Vectors, Matrices, and the Shape of Data

*Linear algebra as the language ML is written in. Geometry first, algebra second.*
Prerequisites: high-school algebra. Accent `1A5276`.

**Status:** complete. All chapters written, edited by chapter editors, then
edited as a volume. Builds cleanly with `bash ../shared/build.sh`: no errors,
no undefined or duplicate references, no duplicate PDF anchors, no overfull
box above 10pt (largest is about 9pt). Last full rebuild and volume pass:
2026-12-20, after the second round of chapter edits (Chs 2–8).

**Size:** 359 PDF pages (10 front matter, 301 main text, 48 solutions).
100 figures (99 in chapters, 11 to 14 per chapter, plus the preface roadmap),
mixing matplotlib (80 generated PDFs from `figures/src/`) and inline TikZ.
80 exercises (10 per chapter), all with fully worked solutions.

## Front matter

- **Preface** (`chapters/00-preface.tex`, 3 pp.): what the volume is for, why
  linear algebra is ML's native language, prerequisites, a guided tour with a
  TikZ roadmap figure (objects → machines → structure → in practice), and
  what comes next (Vols 2–4).
- Shared *How to Read This Book* (`../shared/howto.tex`).

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Data Is Geometry | 1–36 | Photos, sentences and shoppers become lists of numbers, lists become points and arrows, closeness becomes similarity; embeddings (king − man + woman) and the strange geometry of high dimensions. |
| 2 | The Dot Product and Its Friends | 37–74 | One operation, multiply-and-add, measures alignment: angles, projection, cosine similarity, Cauchy–Schwarz, L1/L2/L∞ norms, and the two jobs it does in AI, nearest-neighbour search and attention. |
| 3 | Matrices Are Machines | 75–110 | A matrix is a linear map read off from where the basis vectors land; a gallery of machines (rotation, shear, projection), composition, four ways to multiply, and a neural-network layer as a matrix with a bend. |
| 4 | Solving, Inverting, and Least Squares | 111–148 | Running the machine backwards: elimination, rank and the four subspaces, inverses, the determinant as volume scaling, and least squares as projection onto the column space (Gauss and Ceres). |
| 5 | Eigenvectors: The Directions That Survive | 149–190 | Directions a machine doesn't turn: characteristic equation, diagonalisation, power iteration, Markov chains and PageRank, the spectral theorem, quadratic forms, and covariance matrices as the shape of a cloud. |
| 6 | The Singular Value Decomposition | 191–227 | Every matrix is rotate–stretch–rotate: SVD from AᵀA, low-rank layers and Eckart–Young (image compression), the Netflix Prize, the pseudoinverse, and the condition number. |
| 7 | Finding Structure: PCA and Low-Rank Thinking | 228–261 | PCA derived twice (max variance, min reconstruction error), computed with the SVD, eigenfaces, choosing k, whitening, where linear methods stop, and low rank in modern ML (LSA, word2vec, LoRA). |
| 8 | Tensors, Shapes, and Computing in Bulk | 262–301 | The shapes real code manipulates: tensors, broadcasting (and its silent bug), strides and views, einsum (multi-head attention scores), FLOP counting and memory traffic, splitting attention heads with reshape, and a first taste of matrix calculus (least squares from the bottom of the bowl). |
| — | Solutions to the Exercises | 302–349 | One TOC-listed section per chapter, every exercise fully worked. |

## Hand-offs (end of chapter → next bridge)

1 → 2: Distance tells us how far apart vectors are, but not whether they point
the same way; the dot product measures alignment.
2 → 3: Stack the vectors we keep dotting against as rows, and the batch becomes
one object acting on a vector: a matrix, a machine that moves all of space.
3 → 4: We ran machines forwards; now run them backwards. When can a machine be
undone, what does a projection lose, and what's the best input when none is exact?
4 → 5: Which inputs does a machine send back to themselves, merely stretched?
Null spaces and determinants find them: det(A − λI) = 0.
5 → 6: Eigenvectors need square, preferably symmetric, matrices; AᵀA is always
symmetric, and from its eigenvectors we build the SVD of any matrix.
6 → 7: Point the SVD at a data table and ask which directions the cloud spreads
along most: PCA, tied back to Chapter 5's covariance matrices.
7 → 8: Real arrays have more than two indices; take linear algebra to tensors,
batching, broadcasting and einsum, plus the gradients Volume 2 will use.
8 → Vol 2: You can describe, transform, factor and compress data, but not yet
*learn* the matrices; that needs calculus and optimisation.

## Volume-edit changes (consistency pass)

- Wrote the preface with a roadmap figure.
- Hard-coded in-volume chapter numbers in Ch 1 and Ch 8 replaced by `\ref{ch:NN}`.
- Removed the duplicated LSA/LoRA paragraph in Ch 6 (it used `PQᵀ` while Ch 7
  uses `BA`); Ch 6 now gives a two-sentence pointer to Ch 7, where the topic belongs.
- Ch 4 said that Volume 2 would confirm the normal equations with calculus;
  it now points to Ch 8, which does that, and to Volume 2 for the full treatment.
- Ch 8 wrote the data mean as μ; changed to x̄ to match Chs 1, 5 and 7.
- Ch 8's final hand-off sentence reworded to match its growing-square figure.
- Source notation unified: stray `\mathbf`, `\mathbb{R}`, `^{\mathsf{T}}` in
  captions replaced by `\vect`/`\mat`, `\R`, `\T`. They render the same, but the
  source is now consistent.
- Solutions back matter: each chapter's section is now in the TOC, with
  "Solutions: Chapter N" running heads.
- `main.tex`: TOC depth set to sections (TOC down from 7 to 3 pages); unique
  hyperref anchors for chapter-numbered boxes and the title page (removes
  roughly 65 duplicate-destination warnings, so box links jump to the right chapter).
- Fixed a 16pt overfull line in solution 3.2; tightened exercise 7.10 so Ch 7
  no longer ends with a two-line orphan page.

### Second volume pass (after chapter re-edits)

- Full rebuild: no errors, no undefined/duplicate references, 9 overfull
  boxes, all under 10pt.
- All earlier consistency fixes were checked and survive the re-edits
  (`\ref{ch:NN}` links, the Ch 6 LoRA pointer, x̄ in Ch 8, Ch 4 → Ch 8 pointer).
- Ch 5 bridge now picks up Ch 4's hand-off (it says outright that null spaces
  and det(A − λI) are how the eigenvectors are found).
- Ch 5: hard-coded "Exercise 3.4" is now `Exercise~\ref{exr:ch03-rotations}`.
- Norm notation unified: Ch 2 captions (`\|v\|`) and Ch 8 (`\lVert…\rVert`)
  now use `\norm{}`, as the other chapters do.
- Checked again: bridges and hand-offs match in every chapter pair (1→2 …
  7→8, 8→Vol 2); covariance (1/N, x̃, C, def:ch05-cov) is the same in Chs 5, 7 and 8;
  every `\seevol` target matches the SERIES_PLAN.md chapter titles; the overlaps
  between Ch 2/8 (attention), Ch 3/8 (FLOPs), Ch 5/7 (variance along a direction)
  and Ch 6/7 (Eckart–Young, LSA/Netflix) are written as explicit
  back-references, not repeats.

## Known limitations

- **Length:** chapters run about 9.5–11.5k words of source text (detex count,
  including math and captions), so the volume is about 359 pages against the
  series plan's 120–170. The chapters are dense, not padded, but a future pass
  could move some whybox and inpractice material into exercises.
- Several figures sit alone on float pages, centred with white space above and
  below (e.g. Figs 8.6 and 8.11). They're acceptable, but placement could be
  tuned by hand.
- Remaining overfull boxes are all under 10pt (nine, largest about 9pt).
- Ch 8's timing figure is re-measured on every rebuild, so its numbers vary
  slightly. The Ch 7 Novembre counts and the Belhumeur et al. result were
  written from memory and not checked against the sources (no internet).
- Cross-volume pointers (`\seevol{N}{Chapter M}`) follow SERIES_PLAN.md chapter
  numbering and must be re-checked once later volumes are written.
- Fig 6.1 uses the official U.S. Navy portrait of Grace Hopper (public
  domain). Other image-like data (digits, faces) is synthetic and disclosed in
  captions.
