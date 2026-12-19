"""Chapter 1: secant lines through (3, 9) on y = x^2 closing in on the
tangent, and the secant slope 6 + h approaching 6 as h shrinks."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")

f = lambda x: x ** 2
x0 = 3.0
hs = [2.0, 1.0, 0.5]
cols = [lm.GOLD, lm.CORAL, lm.BLUE]
labels = [r"$h=2$: slope 8", r"$h=1$: slope 7", r"$h=0.5$: slope 6.5"]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
# (a) the curve and secants
ax = fig.add_axes([0.06, 0.13, 0.50, 0.76])
xs = np.linspace(0.8, 5.4, 300)
ax.plot(xs, f(xs), color=lm.INK, lw=1.7, zorder=4)
xl = np.array([1.2, 5.4])
for h, c, lab in zip(hs, cols, labels):
    m = (f(x0 + h) - f(x0)) / h
    ax.plot(xl, f(x0) + m * (xl - x0), color=c, lw=1.15, zorder=3, alpha=0.95)
    ax.plot([x0 + h, x0 + h], [0, f(x0 + h)], color=c, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.scatter([x0 + h], [f(x0 + h)], s=20, color=c, zorder=5, edgecolor="white", lw=0.6)
ax.plot(xl, f(x0) + 6 * (xl - x0), color=lm.ACCENT, lw=1.8, ls=(0, (4, 2)), zorder=3)
ax.scatter([x0], [f(x0)], s=32, color=lm.ACCENT, zorder=6, edgecolor="white", lw=0.6)
ax.text(x0 - 0.15, f(x0) + 1.2, r"$(3,\,9)$", ha="right", fontsize=8.5, color=lm.ACCENT)
# labels in a column at upper left, coloured like their lines
for i, (c, lab) in enumerate(zip(cols, labels)):
    ax.text(0.95, 26.5 - 2.6 * i, lab, color=c, fontsize=8)
ax.text(0.95, 26.5 - 2.6 * 3, "tangent: slope 6", color=lm.ACCENT, fontsize=8)
ax.text(4.55, 15.0, r"$y=x^2$", fontsize=9, color=lm.INK)
ax.set_xlim(0.8, 5.4); ax.set_ylim(0, 28)
ax.set_xticks([1, 2, 3, 3.5, 4, 5]); ax.set_xticklabels(["1", "2", "3", "", "4", "5"])
ax.set_yticks([0, 9, 16, 25])
ax.set_xlabel(r"$x$", labelpad=1)
fig.text(0.06, 0.97, r"(a) secants from $(3,9)$ to $(3+h,\,(3+h)^2)$", fontsize=8.5, va="top")

# (b) slope as a function of h
ax = fig.add_axes([0.73, 0.13, 0.26, 0.76])
hh = np.linspace(0.0, 2.1, 100)
ax.plot(hh, 6 + hh, color=lm.GRAY, lw=1.1)
for h, c in zip(hs + [0.25], cols + [lm.GREEN]):
    ax.scatter([h], [6 + h], s=22, color=c, zorder=5, edgecolor="white", lw=0.6)
ax.scatter([0], [6], s=34, facecolor="white", edgecolor=lm.ACCENT, lw=1.5, zorder=6)
lm.annotate(ax, "6: approached,\nnever reached", xy=(0.03, 6.07), xytext=(0.12, 7.55),
            color=lm.ACCENT)
ax.set_xlim(-0.1, 2.15); ax.set_ylim(5.6, 8.3)
ax.set_xticks([0, 0.5, 1, 2]); ax.set_yticks([6, 6.5, 7, 8])
ax.set_xlabel(r"$h$", labelpad=1); ax.set_ylabel("secant slope", labelpad=2)
fig.text(0.68, 0.97, r"(b) secant slope $=6+h$", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch01_secants")
