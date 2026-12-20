"""Ch 8 (margin): zero failures in n trials, and the rule of three.

The probability of seeing no successes in n independent attempts is
(1 - p)^n. The 95% upper bound on p is where this equals 0.05:
p = 1 - 0.05^(1/n), close to 3/n. Curves for n = 30, 100, 300.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, ax = lm.figure(1.6, aspect=1.0)
p = np.linspace(0, 0.14, 400)
ax.axhline(0.05, color=lm.GRAY, lw=0.6, ls=(0, (3, 2)))
ax.text(14, 0.08, "5%", fontsize=7.6, color=lm.GRAY, ha="right")
for n, col, tx in [(30, lm.PURPLE, (0.085, 0.60)), (100, lm.ACCENT, (0.085, 0.76)),
                   (300, lm.CORAL, (0.085, 0.92))]:
    px = 1 - 0.6 ** (1 / n)                # where the curve crosses 0.6
    ax.plot(100 * p, (1 - p) ** n, color=col, lw=1.4)
    u = 1 - 0.05 ** (1 / n)
    ax.plot(100 * u, 0.05, "o", ms=3.5, color=col, mec="white", mew=0.5, zorder=4)
    ax.text(100 * tx[0], tx[1], "$n=%d$" % n, color=col, fontsize=7.6, va="center")
    ax.plot([100 * px, 100 * tx[0] - 0.3], [(1 - px) ** n, tx[1]], color=col, lw=0.5)
ax.set_xlim(0, 14); ax.set_ylim(0, 1)
ax.set_xticks([0, 1, 3, 10]); ax.set_yticks([0, 0.5, 1])
ax.tick_params(labelsize=7.4)
ax.set_xlabel("true success rate $p$ (%)", fontsize=7.8)
ax.set_ylabel("P(no successes)", fontsize=7.8)
lm.save(fig, __file__, "ch08_ruleofthree")
