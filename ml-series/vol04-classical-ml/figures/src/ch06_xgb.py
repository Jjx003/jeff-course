"""Chapter 6: what XGBoost's leaf formula does (Example 6.4's leaves).

  ch06_xgb_leaf  For a single leaf at current score F = 0 (p = 1/2), the
                 true summed log loss as a function of the leaf value w
                 (solid), its second-order Taylor approximation
                 G w + K w^2 / 2 (dashed), and the approximation plus the
                 ridge penalty lambda w^2 / 2 with lambda = 1 (dotted), all
                 shifted so that they agree at w = 0.
                 (a) the unsplit leaf: labels 1, 1, 1, 0 (G = -1, K = 1);
                     the true minimum is at log 3, Newton gives 1, and
                     lambda = 1 gives 0.5.
                 (b) the right child after the split: one example, label 0
                     (G = 0.5, K = 0.25); the true loss has no minimum (it
                     keeps falling as w -> -inf), Newton gives -2, and
                     lambda = 1 gives -0.4.
Everything is computed from the formulas; no data are involved.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")
softplus = lambda a: np.logaddexp(0, a)          # log(1 + e^a)


def leaf_loss(w, ys):
    # log loss of each example with score 0 + w: y=1 -> softplus(-w), y=0 -> softplus(w)
    return sum(softplus(-w) if y == 1 else softplus(w) for y in ys)


cases = [([1, 1, 1, 0], (-1.0, 3.2), "(a) labels 1, 1, 1, 0"),
         ([0], (-3.2, 1.0), "(b) one example, label 0")]
lam = 1.0
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15))
for ax, (ys, (lo, hi), title) in zip(axes, cases):
    ys = np.array(ys)
    p = 0.5
    G = np.sum(p - ys)
    K = len(ys) * p * (1 - p)
    w = np.linspace(lo, hi, 400)
    L0 = leaf_loss(0.0, ys)
    true = leaf_loss(w, ys) - L0
    quad = G * w + 0.5 * K * w ** 2
    pen = quad + 0.5 * lam * w ** 2
    ax.axhline(0, color="#CCCCCC", lw=0.6)
    ax.plot(w, true, color=lm.INK, lw=1.5)
    ax.plot(w, quad, color=lm.ACCENT, lw=1.3, ls=(0, (4, 2)))
    ax.plot(w, pen, color=lm.BLUE, lw=1.3, ls=(0, (1, 1.3)))
    w_newton = -G / K
    w_ridge = -G / (K + lam)
    ax.plot([w_newton], [G * w_newton + 0.5 * K * w_newton ** 2], "o",
            color=lm.ACCENT, ms=4.5, mec="white", mew=0.6, zorder=5)
    ax.plot([w_ridge], [G * w_ridge + 0.5 * (K + lam) * w_ridge ** 2], "o",
            color=lm.BLUE, ms=4.5, mec="white", mew=0.6, zorder=5)
    print(title, "G", G, "K", K, "Newton", w_newton, "ridge", w_ridge)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("leaf value $w$")
    ax.set_xlim(lo, hi)
axes[0].set_ylabel("change in leaf loss")
# panel (a) labels
a = axes[0]
wt = np.log(3)
a.plot([wt], [leaf_loss(wt, [1, 1, 1, 0]) - leaf_loss(0.0, [1, 1, 1, 0])], "o",
       color=lm.INK, ms=4.5, mec="white", mew=0.6, zorder=5)
a.set_ylim(-1.35, 1.6)
lm.annotate(a, "Newton: $w=1$", (1.0, -0.5), (1.55, -1.05), color=lm.ACCENT)
lm.annotate(a, "$\\lambda=1$: $w=0.5$", (0.45, -0.28), (-0.95, -0.8), color=lm.BLUE)
lm.annotate(a, "true best: $w=\\log 3$", (wt, -0.56), (-0.95, -1.25), color=lm.INK)
# panel (b) labels
b = axes[1]
b.set_ylim(-1.2, 1.0)
b.text(-3.1, -1.05, "true loss keeps falling", color=lm.INK, fontsize=7.5)
lm.annotate(b, "Newton: $w=-2$", (-2.0, -0.47), (-3.1, 0.05), color=lm.ACCENT)
lm.annotate(b, "$\\lambda=1$: $w=-0.4$", (-0.4, -0.1), (-0.3, -0.75), color=lm.BLUE)
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=lm.INK, lw=1.5),
      Line2D([], [], color=lm.ACCENT, lw=1.3, ls=(0, (4, 2))),
      Line2D([], [], color=lm.BLUE, lw=1.3, ls=(0, (1, 1.3)))]
fig.legend(hs, ["true log loss", "quadratic approximation",
                "quadratic + ridge ($\\lambda = 1$)"], loc="lower center", ncol=3,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.22), handlelength=2.2)
fig.subplots_adjust(wspace=0.32)
lm.save(fig, __file__, "ch06_xgb_leaf")
