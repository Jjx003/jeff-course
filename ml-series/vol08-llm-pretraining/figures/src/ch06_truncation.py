"""Chapter 6: top-k versus top-p (nucleus) truncation on two real contexts.

Distributions: the Newton toy model's next-word predictions (trigram part,
<unk> removed) after "... the light of" (confident) and "... which is the"
(uncertain).  (a), (b): the 14 most likely words; dark bars are inside the
p = 0.9 nucleus, the dashed line is the k = 10 cut.  (c): cumulative
probability against rank, the curve both rules cut.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch06_toylm import ToyLM

lm.setup(accent="4A235A")
A = lm.ACCENT
model = ToyLM(kappa=None)
K, P = 10, 0.9


def dist(a, b):
    p = model.p_kn(*model.encode([a, b])).copy()
    p[model.unk] = 0
    return p / p.sum()


ctxs = [("the light of", dist("light", "of"), A), ("which is the", dist("is", "the"), lm.CORAL)]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.32)
SHOW = 14
for k, (name, p, col) in enumerate(ctxs):
    ax = fig.add_subplot(gs[0, k])
    order = np.argsort(-p)
    s = p[order]
    c = np.cumsum(s)
    n_nuc = int(np.searchsorted(c, P) + 1)
    x = np.arange(1, SHOW + 1)
    inside = x <= n_nuc
    ax.bar(x[inside], s[:SHOW][inside], color=col, width=0.75)
    ax.bar(x[~inside], s[:SHOW][~inside], color=col, alpha=0.3, width=0.75)
    ax.axvline(K + 0.5, color=lm.INK, lw=0.8, ls="--")
    for i in range(SHOW):
        ax.text(i + 1, s[i] + 0.012 * (1 if k == 0 else 0.15), model.vocab[order[i]], rotation=90,
                ha="center", va="bottom", fontsize=6.4, color="#444444")
    ymax = 0.85 if k == 0 else 0.135
    ax.set_ylim(0, ymax)
    ax.text(K + 0.75, ymax * 0.985, f"$k$ = {K}", fontsize=6.8, va="top", ha="left")
    ax.set_xlim(0.3, SHOW + 0.7)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("rank", labelpad=1)
    ax.set_title(f"({'ab'[k]}) \u201c\u2026 {name}\u201d", fontsize=8.5, loc="left", color=col)
    if k == 0:
        ax.set_ylabel("probability", labelpad=2)
    print(name, n_nuc, c[K - 1])

ax = fig.add_subplot(gs[0, 2])
for name, p, col in ctxs:
    s = np.sort(p)[::-1]
    c = np.cumsum(s)
    r = np.arange(1, len(s) + 1)
    ax.plot(r, c, color=col, lw=1.6)
    n_nuc = int(np.searchsorted(c, P) + 1)
    ax.plot(n_nuc, c[n_nuc - 1], "o", color=col, ms=4, zorder=5)
    ax.plot(K, c[K - 1], "s", color=col, ms=3.6, zorder=5, mfc="white", mew=1.2)
ax.axhline(P, color=lm.GRAY, lw=0.8, ls=":")
ax.axvline(K, color=lm.INK, lw=0.8, ls="--")
ax.text(2300, P - 0.07, f"top-$p$ line\n($p$ = {P})", fontsize=6.8, color="#555555", va="top", ha="right")
ax.text(K * 1.12, 0.05, f"top-$k$ line", fontsize=6.8, color=lm.INK)
ARR = lambda c: dict(arrowstyle="-|>", color=c, lw=0.8, shrinkA=2, shrinkB=3, connectionstyle="arc3,rad=0.15")
ax.annotate("nucleus:\n8 words", (8, 0.895), (1.2, 0.47), color=A, fontsize=7, arrowprops=ARR(A))
ax.annotate("nucleus: 287 words", (287, 0.9), (22, 0.45), color=lm.CORAL, fontsize=7, arrowprops=ARR(lm.CORAL))
ax.set_xscale("log")
ax.set_xlim(1, 2500)
ax.set_ylim(0, 1.02)
ax.set_xlabel("rank (log scale)", labelpad=1)
ax.set_ylabel("cumulative probability", labelpad=2)
ax.set_title("(c) where each rule cuts", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_truncation")
