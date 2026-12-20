"""Chapter 4: gates as soft, learned valves; and how long a gated memory lasts.

  ch04_gating.pdf    (a) the logistic sigmoid as a valve setting; (b) a gate
                     vector multiplying a signal elementwise (the numbers of
                     the worked example in Section 4.2).
  ch04_halflife.pdf  (margin) a memory multiplied by a constant forget-gate
                     value f at every step: f^n for several f.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402


def sig(a):
    return 1 / (1 + np.exp(-a))


# ------------------------------------------------------------------ gating
fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.05))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.32)
ax = fig.add_subplot(gs[0])
z = np.linspace(-6, 6, 400)
ax.axhspan(0, 0.05, color=lm.GRAY, alpha=0.12, lw=0)
ax.axhspan(0.95, 1, color=lm.ACCENT, alpha=0.10, lw=0)
ax.plot(z, sig(z), color=lm.ACCENT, lw=1.9)
ax.text(6.2, 0.085, "closed: blocks", fontsize=7.5, color=lm.GRAY, ha="right")
ax.text(-6.2, 0.885, "open: passes", fontsize=7.5, color=lm.ACCENT)
ax.plot([0], [0.5], "o", color=lm.ACCENT, ms=3.5)
ax.text(0.5, 0.45, "half open", fontsize=7.5, color=lm.INK)
ax.set_xlabel("gate pre-activation $a$")
ax.set_ylabel(r"gate value $\sigma(a)$")
ax.set_yticks([0, 0.5, 1])
ax.set_xticks([-6, -3, 0, 3, 6])
ax.set_title("(a) a sigmoid sets each valve", loc="left", fontsize=8.5)

# (b) gating a vector: three columns of bars drawn in one axes
axb = fig.add_subplot(gs[1])
s = np.array([2.0, -1.0, 4.0])
g = sig(np.array([3.0, 0.0, -3.0]))
prod = g * s
cols = [(0.0, s, 0.30, lm.GRAY, "signal $\\mathbf{s}$", "{:g}"),
        (2.75, g, 1.0, lm.ACCENT, "gate $\\sigma(\\mathbf{a})$", "{:.2f}"),
        (5.25, prod, 0.30, lm.PURPLE, "$\\sigma(\\mathbf{a})\\odot\\mathbf{s}$", "{:.2f}")]
ys = np.array([2.0, 1.0, 0.0])
for x0, d, sc, col, nm, fmt in cols:
    axb.barh(ys, d * sc, left=x0, color=col, height=0.6, alpha=0.9)
    axb.plot([x0, x0], [-0.45, 2.45], color="#999999", lw=0.6)
    for yy, val in zip(ys, d):
        xe = x0 + max(val * sc, 0) + 0.1
        if val < 0:
            xe = x0 + 0.12
        axb.text(xe, yy, fmt.format(val).replace("-", "\u2212"), va="center", fontsize=7.5, color=lm.INK)
    axb.text(x0 + 0.15, 2.75, nm, fontsize=8, ha="left", color=lm.INK)
axb.text(2.2, 1.0, "$\\times$", fontsize=11, ha="center", va="center", color=lm.INK)
axb.text(4.8, 1.0, "$=$", fontsize=11, ha="center", va="center", color=lm.INK)
axb.set_xlim(-0.45, 7.0)
axb.set_ylim(-0.6, 3.1)
axb.axis("off")
axb.set_title("(b) one valve per component", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_gating")

# ------------------------------------------------------------------ half-life
fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.7))
n = np.arange(0, 101)
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls=(0, (3, 2)), zorder=0)
ax.text(100, 0.53, "half left", color=lm.GRAY, fontsize=7, ha="right", va="bottom")
for f, col in [(0.5, lm.GRAY), (0.9, lm.BLUE), (0.99, lm.ACCENT)]:
    ax.plot(n, f ** n, color=col, lw=1.5)
    nh = np.log(2) / -np.log(f)          # exact half-life
    ax.plot([nh], [0.5], "o", color=col, ms=3, zorder=4)
ax.annotate("$f=0.5$", xy=(1.0, 0.53), xytext=(10, 0.68), color=lm.GRAY, fontsize=7,
            va="center", arrowprops=dict(arrowstyle="-", color=lm.GRAY, lw=0.6))
ax.text(22, 0.15, "$0.9$", color=lm.BLUE, fontsize=7)
ax.text(70, 0.72, "$0.99$", color=lm.ACCENT, fontsize=7)
ax.set_xlabel("steps held $n$", fontsize=7, labelpad=1)
ax.set_ylabel("$f^{\\,n}$", fontsize=7, rotation=0, labelpad=7)
ax.tick_params(labelsize=7)
ax.set_yticks([0, 0.5, 1])
ax.set_xticks([0, 50, 100])
ax.set_ylim(0, 1.05)
lm.save(fig, __file__, "ch04_halflife")
