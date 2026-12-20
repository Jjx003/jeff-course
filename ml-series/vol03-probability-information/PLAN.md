# Volume 3 — Uncertainty: Probability, Statistics, and Information

*The mathematics of not knowing, and why every loss function is secretly a probability.*
Prerequisites: Vols 1–2. Accent `1E8449`.

**Status:** complete. All chapters were written, then edited one by one by chapter
editors, then edited together as a volume. `bash ../shared/build.sh` builds cleanly:
no errors, no undefined or duplicate references, no duplicate PDF anchors, and no
overfull box above 10pt (seven boxes, the largest about 8.8pt). Last full rebuild
and volume pass: 2026-12-20.

**Size:** 358 PDF pages: 11 of front matter, 297 of main text (pp. 1–297) and 50 of
solutions (pp. 298–347). There are 107 figures: 106 in the chapters (12 to 14 each)
and the preface roadmap. They mix matplotlib (90 PDFs generated from `figures/src/`)
with inline TikZ. There are 79 exercises (10 per chapter, 9 in Ch 5), every one with
a fully worked solution.

## Front matter

- **Preface** (`chapters/00-preface.tex`, 4 pp.). It covers why probability underlies
  modern ML (every loss is a probability in disguise), what the reader needs from
  Vols 1–2, and a guided tour with a TikZ roadmap figure. The roadmap groups the
  chapters as foundations → distributions → inference → information & computation,
  and dashed arrows mark the side links 1→5 and 3→6. It ends with what comes next
  (Vol 4, plus pointers to Vols 9–10).
- The shared *How to Read This Book* (`../shared/howto.tex`).

## Chapters

| # | Title | Pages | Arc (one line) |
|---|-------|-------|----------------|
| 1 | Probability as Bookkeeping for Belief | 1–35 | Sample spaces, events, the Kolmogorov axioms, frequentist vs Bayesian readings, conditional probability, independence, Bayes' rule, and two traps: the base rate and Monty Hall. History: Pascal & Fermat, Kolmogorov, vos Savant. |
| 2 | Random Variables and Their Summaries | 36–73 | Numbers attached to chance: PMF/PDF/CDF (integrals introduced from scratch), expectation and linearity, variance, joint/marginal/conditional distributions, covariance and correlation, change of variables with the Jacobian, and the law of large numbers. |
| 3 | A Zoo of Distributions | 74–111 | Each distribution from its story: Bernoulli, binomial, categorical, multinomial, Poisson (Bortkiewicz's horses), uniform, exponential, Beta, Dirichlet. Then the exponential family, sufficient statistics and conjugacy as "updating by counting". |
| 4 | The Gaussian, Everywhere | 112–146 | The bell built from scratch, the CLT simulated and proved via MGFs, the multivariate Gaussian built by stretch-rotate-shift, covariance ellipses and the Mahalanobis distance, marginals and conditionals derived, and why Gaussians dominate. |
| 5 | Bayes' Theorem and Inference | 147–182 | Prior, likelihood and posterior. Grid posteriors, sequential Beta updating shown as strips, Gaussian updating (the car and the Kalman filter), posterior summaries and credible intervals, predictive distributions, and Bayes factors. History: Bayes, Price, Laplace. |
| 6 | Estimation: Maximum Likelihood and MAP | 183–219 | The likelihood, MLE (Bernoulli, Gaussian, the tank problem), MLE as least squares, other losses as other noise models, MAP as regularization, bias, variance and MSE of estimators, and Fisher information and the Cramér–Rao bound. History: Fisher (1922). |
| 7 | Information Theory for Learning | 220–256 | Surprise and entropy (Shannon 1948), source coding, cross-entropy as *the* classification loss (the softmax gradient), KL divergence and its mode-seeking vs mass-covering behaviour, maximum entropy, mutual information, and compression = prediction (perplexity, n-grams on the book's own text). |
| 8 | Sampling and Monte Carlo | 257–297 | Monte Carlo estimates and their 1/√N error, inverse-CDF, rejection and importance sampling, Markov chains and detailed balance, Metropolis and Gibbs, effective sample size, and the reparameterization trick vs the score-function estimator (a preview of VAEs). |
| — | Solutions to the Exercises | 298–347 | One section per chapter, each listed in the TOC, with "Solutions: Chapter N" running heads. |

## Hand-offs (end of chapter → next bridge)

- **1 → 2:** Questions so far were about events; most quantities we care about are *numbers*, so the next step is random variables and their summaries.
- **2 → 3:** A few distributions keep recurring because a few situations keep recurring; the zoo opens and turns out to be one family.
- **3 → 4:** The bell curve was held back from the zoo because it deserves a chapter of its own: why sums turn Gaussian, and how to slice and condition Gaussians.
- **4 → 5:** Gaussian conditioning was learning from evidence, a special case of Bayes' theorem; it now becomes a full method of inference.
- **5 → 6:** Full posteriors are out of reach for big models, so take the single most plausible value: MLE and MAP, with squared error and weight decay unmasked.
- **6 → 7:** The average surprise −(1/N)Σ log p, already borrowed as "cross-entropy", gets its meaning: code length, and a divergence between the world and the model.
- **7 → 8:** Every quantity in Ch 7 is an expectation, and real ones have astronomically many terms, so we replace sums by sample averages.
- **8 → Vol 4:** The machinery goes to work on learning from data: regression as MLE, classification losses as cross-entropies, regularizers as priors, EM (Vol 4 Chs 2, 4, 7).

## Volume-edit changes (consistency pass)

- Wrote the preface, with its roadmap figure.
- `main.tex`: unique hyperref anchors for chapter-numbered boxes and the title page, and TOC depth set to chapters and sections (both as in Vol 1).
- Solutions back matter: each chapter's section is now listed in the TOC, with "Solutions: Chapter N" running heads.
- Bridges and hand-offs:
  - Ch 3's bridge and Ch 4's bridge no longer repeat their predecessors' closing phrases word for word.
  - Ch 6's hand-off and Ch 7's bridge now agree that Ch 6 already uses the name "cross-entropy" and Ch 7 supplies its meaning. Before, both claimed Ch 7 "names" it.
  - Ch 8's bridge now picks up Ch 7's hand-off: everything we want is an expectation.
  - Ch 8's Vol 4 pointer is narrowed from "Chapters 1–8" to the relevant Chs 2, 4 and 7.
- Duplication: the Kalman filter (Rudolf Kálmán, 1960, Apollo, phones) was told in both Ch 4 and Ch 5. Ch 4 now keeps one sentence and points to Ch 5, where it is built as Bayesian updating in a loop.
- Notation:
  - Ch 6 gets a sidenote explaining the switch from n trials (Chs 3, 5) to the series' N, and noting that in the tank problem N is the unknown number of tanks.
  - Ch 4 had a stray `\mathbf{u}`; it is now `\vect{u}`.
  - Ch 7's n-gram caption now uses `\ref{ch:NN}`.
- Checked and left unchanged:
  - Every in-volume `\ref{ch:NN}` claim (about 175) matches what the target chapter actually contains (e.g. the Laplace distribution in Ch 4, the median and absolute error in Ch 2, the soap bubble in Ch 4, the billiard identity in Ch 3).
  - The Gaussian notation N(μ, σ²) vs N(x | μ, σ²) is defined in Ch 4 and used consistently.
  - P(·) is used for events and p(·) for distributions (the Ch 1 sidenote announces the switch). Click probabilities are q in Ch 2 and θ from Ch 3 on (a Ch 3 sidenote announces it).
  - Ch 7's compression numbers were re-run after the edits: 229k characters, best 1.92 bits/char, zlib 2.66, matching the rounded prose.

## Known limitations

- **Length:** chapters run about 9.2–11.4k words of source text (detex, including math, captions and code). They are 35–41 pages each, against the bible's 20–30, and the volume is 358 pages. The chapter editors judged the prose near the 8,500-word limit; figures account for most of the extra pages.
- **Layout quirks:**
  - A quarter-page gap where the Ch 5 total-variance whybox splits.
  - Two boxes split by floats in Ch 3 (the exponential definition and the ∂A whybox).
  - A 2-line spill of the Ch 7 cross-entropy whybox, and a 3-line break in a Ch 7 listing.
  - In the solutions, a page shared by two chapters carries the later chapter's running head.
- **Small figures:** Ch 4's stretch-rotate-shift panels are small and clip a few samples.
- **Drift:** Ch 7's compression figures are computed from the text of Chs 1–6 at build time. If those chapters change, re-run `figures/src/ch07_compression.py` and update the rounded numbers in the prose (a tex comment marks the place).
- **Cross-volume pointers:** `\seevol{N}{Chapter M}` follows the SERIES_PLAN.md numbering and must be re-checked once later volumes exist.
- **Sources:** history and attributions were checked from memory, with no internet access, and doubtful details were softened.
