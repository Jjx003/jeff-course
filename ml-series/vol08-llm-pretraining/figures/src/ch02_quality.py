"""Chapter 2: keeping documents by quality score (GPT-3-style Pareto sampling).

Figure ch02_quality:
  (a) probability of keeping a document as a function of its classifier score s,
      for the rule  keep  <=>  X > 1 - s,  X ~ numpy.random.pareto(alpha),
      i.e. P(keep) = (2 - s)^(-alpha); a (a hard threshold is discussed in the text).
  (b) a simulated crawl: scores drawn from a synthetic Beta(1.6, 4) distribution
      (a stand-in; real score distributions are not reproduced here), with the
      documents the alpha = 9 rule keeps (an actual random draw, seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                              gridspec_kw=dict(wspace=0.38))
s = np.linspace(0, 1, 400)
for alpha, col, xy in [(1, lm.GOLD, (0.08, 0.62)), (3, lm.BLUE, (0.08, 0.17)), (9, A, (0.30, 0.0062))]:
    ax.semilogy(s, (2 - s) ** (-alpha), color=col, lw=1.6)
    ax.text(*xy, rf"$\alpha={alpha}$", color=col, fontsize=8)
ax.plot([0.5], [1.5 ** -9], "o", color=A, ms=3.5)
lm.annotate(ax, "$s=0.5$: kept\nwith prob.\n$1.5^{-9}\\approx 0.026$", xy=(0.5, 1.5 ** -9),
            xytext=(0.58, 0.0017), color=A)
ax.set_ylim(1e-3, 1.6)
ax.set_xlim(0, 1)
ax.set_xlabel("quality score $s$")
ax.set_ylabel("probability of keeping")
ax.set_title("(a) the keep rule", fontsize=8.5, loc="left")

rng = np.random.default_rng(2)
n = 200_000
scores = rng.beta(1.6, 4, n)
keep = rng.pareto(9, n) > 1 - scores
bins = np.linspace(0, 1, 41)
ax2.hist(scores, bins=bins, color=lm.GRAY, alpha=0.35, label="all")
ax2.hist(scores[keep], bins=bins, color=A, alpha=0.9)
ax2.set_yscale("log")
ax2.set_xlim(0, 1)
ax2.set_xlabel("quality score $s$")
ax2.set_ylabel("documents (log scale)")
ax2.set_title("(b) a simulated crawl", fontsize=8.5, loc="left")
ax2.text(0.42, 6000, "whole crawl", color="#666666", fontsize=7.5)
ax2.text(0.56, 330, f"kept: {100*keep.mean():.1f}%", color=A, fontsize=7.5)
lo = keep[scores < 0.3].mean()
print("kept frac", keep.mean(), "kept among s<0.3", lo, "share of kept with s<0.5", (scores[keep] < 0.5).mean())
lm.save(fig, __file__, "ch02_quality")
