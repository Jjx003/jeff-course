"""Chapter 1: inductive bias. Six data points; three hypotheses that all
pass exactly through every one of them (zero training error) yet disagree
everywhere else: the 1-nearest-neighbour staircase, straight-line
interpolation ('join the dots'), and the unique degree-5 polynomial."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")

x = np.array([0.4, 1.3, 2.0, 3.0, 4.1, 4.8])
y = np.array([1.0, 2.1, 1.7, 2.6, 2.2, 3.1])

g = np.linspace(0, 6.6, 1320)
nn = y[np.abs(g[:, None] - x[None]).argmin(1)]
lin = np.interp(g, x, y)           # join the dots ...
lo, hi = g < x[0], g > x[-1]        # ... and extend the end segments in straight lines
lin[lo] = y[0] + (g[lo] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
lin[hi] = y[-1] + (g[hi] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
coef = np.polyfit(x, y, 5)
poly = np.polyval(coef, g)
assert np.allclose(np.polyval(coef, x), y, atol=1e-8)

for q in (0.8, 5.6):
    i = np.abs(g - q).argmin()
    print(f"x={q}: 1-NN {nn[i]:.2f}  join-dots {lin[i]:.2f}  poly {poly[i]:.2f}")

fig, ax = lm.figure("text", aspect=0.5)
ax.plot(g, nn, color=lm.BLUE, lw=1.4, drawstyle="steps-mid")
ax.plot(g, lin, color=lm.GREEN, lw=1.4)
ax.plot(g, poly, color=lm.PURPLE, lw=1.4)
ax.scatter(x, y, s=28, color=lm.INK, zorder=5)
for q in (0.8, 5.6):
    ax.axvline(q, color=lm.GRAY, lw=0.7, ls=":")
    ax.text(q + 0.08, 0.15, "?", ha="left", va="bottom", fontsize=11, color=lm.ACCENT, fontweight="bold")
ax.text(6.55, 2.95, "nearest\nneighbour", color=lm.BLUE, fontsize=8, ha="right", va="top")
ax.text(5.75, 3.55, "join the\ndots", color=lm.GREEN, fontsize=8, ha="left", va="bottom")
ax.text(4.35, 4.75, "degree-5\npolynomial", color=lm.PURPLE, fontsize=8, ha="right", va="top")
ax.text(5.6, 5.06, "polynomial says 17.5 here (far off the top)", color=lm.PURPLE, fontsize=7,
        va="bottom", ha="right", clip_on=False)
ax.set_xlim(0, 6.6); ax.set_ylim(0, 5.0)
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
lm.save(fig, __file__, "ch01_inductive_bias")
