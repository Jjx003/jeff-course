"""Chapter 1: why the tangent is the *best* line through a point.
Lines of slope m through (4, 2) on y = sqrt(x); their relative error
|f(4+h) - (2 + m h)| / |h| tends to |m - 1/4|, which is zero only for m = 1/4."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")
f = np.sqrt
x0, y0, d = 4.0, 2.0, 0.25
slopes = [0.10, 0.25, 0.40]
cols = [lm.BLUE, lm.ACCENT, lm.CORAL]
names = [r"$m=0.10$", r"$m=0.25$ (tangent)", r"$m=0.40$"]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
ax = fig.add_axes([0.06, 0.15, 0.40, 0.72])
xs = np.linspace(0.0, 9.0, 400)
ax.plot(xs, f(xs), color=lm.INK, lw=1.7, zorder=4)
for m, c in zip(slopes, cols):
    ax.plot(xs, y0 + m * (xs - x0), color=c, lw=1.6 if m == d else 1.1,
            ls=(0, (4, 2)) if m == d else "-", zorder=3)
ax.scatter([x0], [y0], s=28, color=lm.INK, zorder=6, edgecolor="white", lw=0.6)
ax.text(x0 + 0.15, y0 - 0.35, r"$(4,\,2)$", fontsize=8.5)
ax.text(1.6, 0.55, r"$y=\sqrt{x}$", fontsize=9)
ax.text(8.0, y0 + 0.10 * 4 - 0.28, names[0], color=cols[0], fontsize=7.8, ha="center")
lm.annotate(ax, names[2], xy=(6.6, 3.04), xytext=(3.9, 3.7), color=cols[2])
lm.annotate(ax, names[1], xy=(7.2, 2.8), xytext=(5.2, 1.0), color=cols[1])
ax.set_xlim(0, 9.1); ax.set_ylim(0, 4.1)
ax.set_xticks([0, 2, 4, 6, 8]); ax.set_yticks([0, 1, 2, 3, 4])
ax.set_xlabel(r"$x$", labelpad=1)
fig.text(0.06, 0.97, "(a) three lines through the same point", fontsize=8.5, va="top")

ax = fig.add_axes([0.60, 0.15, 0.38, 0.72])
h = np.logspace(-4, 0.4, 200)
for m, c in zip(slopes, cols):
    err = np.abs(f(x0 + h) - (y0 + m * h)) / h
    ax.loglog(h, err, color=c, lw=1.6 if m == d else 1.2, ls=(0, (4, 2)) if m == d else "-")
ax.set_xlim(1e-4, 2.5); ax.set_ylim(1e-6, 1)
ax.set_xlabel(r"step size $h$ (shrinking $\rightarrow$)", labelpad=1)
ax.set_ylabel(r"error $\div$ $h$", labelpad=2)
ax.text(1.5e-2, 0.24, r"$m=0.10$ and $m=0.40$: level off at $0.15$", fontsize=7.5, ha="center", color=lm.INK)
lm.annotate(ax, "only the tangent's\nerror shrinks\nfaster than $h$", xy=(1e-3, 1.6e-5),
            xytext=(3e-3, 4e-4), color=lm.ACCENT)
ax.invert_xaxis()
fig.text(0.56, 0.97, r"(b) error per unit step, as $h \to 0$", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch01_best_line")
