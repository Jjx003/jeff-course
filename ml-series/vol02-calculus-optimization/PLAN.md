# Volume 2 — Change and Descent: Calculus and Optimization for Learning

*How things change, and how to roll downhill in a million dimensions.*
Prerequisites: Vol 1. Accent `6C3483`.

**Status:** complete. All seven chapters written, edited by chapter editors,
then edited as a volume. Builds cleanly with `bash ../shared/build.sh`: no
errors, no undefined or multiply-defined references, no duplicate-destination
warnings, no overfull box above 10pt (8 boxes, largest 5.3pt). Last full
rebuild and volume pass: 2026-12-20.

**Size:** 310 PDF pages (9 front matter, 255 main text, 46 solutions).
90 figures: 81 full-width or wide figures in the chapters (10 to 13 per
chapter), 8 margin figures, and the preface roadmap. They mix matplotlib (57
scripts in `figures/src/` producing 74 PDFs) and inline TikZ.
67 exercises (9 or 10 per chapter), all with fully worked solutions.

## Front matter

- **Preface** (`chapters/00-preface.tex`, 3 pp.): calculus as "which way
  should I nudge this number?", what Vol 1 supplied and what this volume adds,
  prerequisites (Vol 1; no prior calculus), a guided tour with a TikZ roadmap
  (differentiating: Chs 1–3; descending: Chs 4–7; Chs 6 and 7 both branch
  from Ch 5), and what comes next (Vols 3–5).
- Shared *How to Read This Book* (`../shared/howto.tex`).

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | The Derivative as a Local Linear Map | 1–35 | Zoom in until a curve is a line: secants to limits, the derivative as the best linear approximation (a 1×1 linear map), every rule from one move, the chain rule as stretches multiplying, Newton vs. Leibniz, and numerical derivatives with their rounding-error trap. |
| 2 | Many Variables: Partial Derivatives and the Gradient | 36–72 | Landscapes and contour maps, partials as slices, the gradient as one arrow of slopes, linearisation (tangent planes), steepest ascent and perpendicularity to contours via the directional derivative, and the Jacobian of vector-valued maps and NN layers. |
| 3 | The Chain Rule and Computational Graphs | 73–110 | The chain rule as Jacobian products, "multiply along paths, add across them", computational graphs, forward mode (dual numbers) vs. reverse mode (adjoints), why reverse wins for scalar losses, its memory price (checkpointing), and matrix calculus with shape discipline. |
| 4 | Curvature: Taylor, Hessians, and Convexity | 111–147 | Taylor's best parabola with error bound, the Hessian, eigenvalues as directional curvature, the second-derivative test and saddles, the condition number as valley shape, convex sets and functions (local = global), why NNs aren't convex, and Jensen's inequality. |
| 5 | Gradient Descent and Its Dynamics | 148–183 | Exact analysis on a parabola and on a quadratic bowl (converges iff η < 2/λ_max), the condition number sets the pace and causes zig-zag, sufficient decrease, line search, heavy-ball and Nesterov momentum, Newton's method and why it doesn't scale; Rosenbrock showdown. |
| 6 | Constraints and Lagrange Multipliers | 184–219 | Tangency of level sets, the Lagrangian and the multiplier as a price, inequality constraints and KKT, weak/strong duality as lower bounds, and ML examples: max entropy → softmax, projection onto the simplex, PCA in one line, support vectors. |
| 7 | Noisy Descent: Stochastic Optimization | 220–255 | Empirical risk as an average, minibatch gradients as unbiased estimates with variance ∝ 1/B, SGD's noise floor, Robbins–Monro and practical schedules, AdaGrad/RMSProp/Adam as per-parameter learning rates, and the implicit-regularisation teaser (flat vs. sharp minima, loss-landscape slices). |
| — | Solutions to the Exercises | 256–301 | One TOC-listed section per chapter, with "Solutions: Chapter N" running heads; every exercise fully worked. |

## Hand-offs (end of chapter → next bridge)

1 → 2: Real losses have millions of knobs; zoom in on surfaces instead of
curves and meet the gradient, the vector of slopes whose negative every
optimiser follows.
2 → 3: ML functions are chains of simple pieces; the derivative of a chain is
the product of Jacobians, and running the product backwards (backprop) gives
every partial at once.
3 → 4: The gradient says which way is downhill, not how the slope changes;
second derivatives, collected in the Hessian (the Jacobian of the gradient),
tell bowls from saddles, and convexity guarantees one valley.
4 → 5: Put a ball on the landscape: on a quadratic bowl the Hessian's
eigenvalues decide everything (step cap, pace, zig-zag), then momentum and
Newton's method.
5 → 6 and 7: Many problems have strings attached (Ch 6: Lagrange multipliers,
again gradients and contours); Ch 7 returns to gradient descent and adds noise.
6 → 7: Exact gradients cost a full pass over the data; estimate them from a
small random batch instead.
7 → Vol 3: We kept borrowing averages, variance, independence and the
squared-error loss; Volume 3 builds probability properly and explains where
losses come from.

## Volume-edit changes (consistency pass)

- Wrote the preface with a roadmap figure.
- `main.tex`: unique hyperref anchors for chapter-numbered boxes and the
  title page; TOC depth set to sections (as in Vol 1).
- Solutions back matter: each chapter's section added to the TOC, with
  "Solutions: Chapter N" running heads.
- Loss notation: Ch 1 wrote the running loss as `L(w)`; changed to
  `\mathcal{L}(w)` (chapter, solutions and the `ch01_loss` figure labels) to
  match Chs 2–7 and the style bible. Ch 5's back-reference to Ch 1's step
  `h = −η L′(w)` updated to match.
- Ch 6 uses `\mathcal{L}` for the Lagrangian (universal convention); added a
  sidenote flagging the deviation from "loss", as §7 of the style bible requires.
- Ch 5 `\mathbf{H}` → `\mat{H}`.
- Duplication: Ch 5 recomputed the GPT-3 Hessian size already derived in Ch 4;
  it now cites Ch 4's figure and keeps only the new zettabyte point.
- Cross-volume references written as plain "Volume~1, Chapter~N" in Chs 2–3
  and the Ch 2 solutions converted to `\seevol{1}{Chapter N}`.
- Checked every bridge against the previous chapter's hand-off and every
  in-volume back/forward reference (all use `\ref{ch:NN}`; no hard-coded
  in-volume chapter numbers; no "next/previous chapter" phrasing). The
  running line-fit example (data (0,1),(1,3),(2,4),(3,6); minimum (1.6, 1.1),
  loss 0.05; Hessian [[7,3],[3,2]]; gradient (−14.5, −7) at the origin) is
  consistent across Chs 2, 4, 5 and 7.

## Known limitations

- Every chapter runs 35–38 pages and roughly 8,000–9,000 words of prose,
  above the style bible's 20–30 pages / 8,500 words. The extra length is
  mostly figures, worked examples and whyboxes, so we kept it.
- Ch 3 uses small conditional page-break lines
  (`\ifdim\dimexpr\pagegoal-\pagetotal...\newpage\fi`) to keep boxes whole.
  The style bible doesn't cover these. They are tied to the current layout
  and should be re-checked or removed after any big edit.
- Some boxes still split across pages (Ch 1 "Slope zero" pitfall and Newton
  history box; two whyboxes in Ch 3; Ch 5 history and in-practice boxes in
  §§5.5–5.6). The Ch 1 NumPy listing breaks across pages.
- Solutions 3.7: the dual-number listing sits in a minipage, so it jumps to
  the next page and leaves the bottom half of p. 271 empty.
- Ch 5 has 15 figures counting margin figures, slightly over the 8–14 guide.
- Some small figure labels (Ch 7 Fig 7.8 step labels; Ch 2 3D tick labels at
  7pt) sit right at the 7pt minimum.
- The Ch 4 Rockafellar epigraph matches known sources, but its exact
  punctuation could not be checked against the original.
