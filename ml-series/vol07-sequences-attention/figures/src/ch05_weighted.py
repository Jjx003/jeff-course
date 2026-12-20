"""Chapter 5: the geometry of an attention read-out.

Uses the numbers of the worked example in Section 5.4: three annotations
h_1=(1,0) "the", h_2=(0,1) "black", h_3=(1,1) "cat", additive scores
e_j = v^T tanh(q + h_j) with q = W s = (-0.5,-0.5), U = I, v = (1, 2).

  ch05_weighted.pdf  (a) the context vector as a weighted average, with the
                     gradient directions dc/de_k = alpha_k (h_k - c);
                     (b) the path of c as all scores are multiplied by beta.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
words = ["the", "black", "cat"]
q = np.array([-0.5, -0.5])
v = np.array([1.0, 2.0])
e = np.tanh(q + H) @ v
alpha = np.exp(e) / np.exp(e).sum()
c = alpha @ H
print("scores", e.round(4), "alpha", alpha.round(4), "c", c.round(4))
grad = alpha[:, None] * (H - c)
print("dc/de_k", grad.round(4))

cols = [lm.BLUE, lm.GREEN, lm.ACCENT]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.85),
                             gridspec_kw=dict(wspace=0.12))
for ax in (a1, a2):
    ax.add_patch(Polygon(H, closed=True, facecolor=lm.GOLD, alpha=0.13, edgecolor=lm.GOLD,
                         lw=0.8))
    ax.set_xlim(-0.42, 1.62)
    ax.set_ylim(-0.28, 1.32)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])

# (a) weighted average + gradient arrows
offs = [(0.09, 0.0), (-0.06, 0.17), (0.13, 0.0)]
for j in range(3):
    a1.plot([c[0], H[j, 0]], [c[1], H[j, 1]], color=cols[j], lw=0.7, ls=(0, (3, 2)), alpha=0.8)
    a1.scatter(*H[j], s=650 * alpha[j] + 25, color=cols[j], zorder=3, edgecolor="white", lw=0.8)
    a1.text(H[j, 0] + offs[j][0], H[j, 1] + offs[j][1],
            rf"$\mathbf{{h}}_{j+1}$ {words[j]}" + "\n" + rf"$\alpha_{j+1}={alpha[j]:.3f}$",
            fontsize=8, color=cols[j], va="center", ha="left" if j != 1 else "center")
    s = 2.0
    a1.annotate("", xy=c + s * grad[j], xytext=c,
                arrowprops=dict(arrowstyle="-|>", color=cols[j], lw=1.2, shrinkA=0, shrinkB=0))
a1.scatter(*c, s=42, color=lm.INK, zorder=4, marker="D")
a1.text(c[0] - 0.08, c[1] - 0.13, r"$\mathbf{c}=(0.745,\,0.899)$", fontsize=8, ha="right",
        color=lm.INK)
a1.text(0.2, 0.22, "shaded: every\npossible weighted\naverage of the three", fontsize=7.5,
        color=lm.WARN, ha="center", style="italic")
a1.set_title(r"(a) $\mathbf{c}=\sum_j \alpha_j \mathbf{h}_j$, and which way it moves",
             loc="left", fontsize=8.5)

# (b) path of c(beta) as scores are scaled
betas = np.concatenate([-np.logspace(1.3, -2, 200), [0], np.logspace(-2, 1.3, 200)])
path = []
for b in betas:
    w = np.exp(b * e - (b * e).max()); w /= w.sum()
    path.append(w @ H)
path = np.array(path)
a2.plot(path[:, 0], path[:, 1], color=lm.ACCENT, lw=1.6)
for j in range(3):
    a2.scatter(*H[j], s=40, color=cols[j], zorder=3)
    a2.text(H[j, 0] + offs[j][0], H[j, 1] + offs[j][1] * 0.6,
            rf"$\mathbf{{h}}_{j+1}$ {words[j]}", fontsize=8, color=cols[j], va="center",
            ha="left" if j != 1 else "center")
marks = [(-5, "$\\beta=-5$", (-0.06, 0.0, "right")),
         (0, "$\\beta=0$: plain mean", (-0.06, 0.0, "right")),
         (1, "$\\beta=1$: our scores", (-0.06, 0.0, "right")),
         (5, "$\\beta=5$", (-0.07, 0.05, "right"))]
for b, lab, (dx, dy, ha) in marks:
    w = np.exp(b * e - (b * e).max()); w /= w.sum()
    p = w @ H
    a2.scatter(*p, s=22, color=lm.INK, zorder=4)
    a2.text(p[0] + dx, p[1] + dy, lab, fontsize=7.5, color=lm.INK, ha=ha, va="center")
a2.annotate("", xy=path[-1], xytext=path[-40],
            arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.2))
a2.text(1.12, 0.62, r"$\beta\to+\infty$:" + "\nall weight on\nthe top score", fontsize=7.5,
        color=lm.ACCENT, va="center")
a2.text(1.12, 0.2, r"$\beta\to-\infty$:" + "\nall weight on\nthe lowest", fontsize=7.5,
        color=lm.ACCENT, va="center")
a2.set_title(r"(b) scaling every score by $\beta$", loc="left", fontsize=8.5)
a2.set_yticklabels([])
lm.save(fig, __file__, "ch05_weighted")
