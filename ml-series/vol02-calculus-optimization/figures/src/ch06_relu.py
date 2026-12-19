"""Projecting a number onto x >= 0 is the ReLU; KKT tells the three cases apart."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, FEAS, label, white_halo

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.75), sharey=True)
x = np.linspace(-2.2, 2.2, 400)
for ax, a, ttl in zip(axes, [1.2, 0.0, -1.0], ["(a) $a=1.2$", "(b) $a=0$", "(c) $a=-1$"]):
    ax.axvspan(0, 2.2, color=FEAS, zorder=0)
    ax.axvline(0, color=lm.GREEN, lw=1.0)
    ax.plot(x, (x - a) ** 2, color=lm.GRAY, lw=1.0, ls="--")
    xf = x[x >= 0]
    ax.plot(xf, (xf - a) ** 2, color=lm.ACCENT, lw=1.8)
    xs = max(a, 0.0) + 0.0; mu = abs(2 * max(-a, 0.0))
    ax.plot(xs, (xs - a) ** 2, "o", color=lm.GOLD, mec="white", ms=6, zorder=5)
    if a < 0:
        ax.plot([-0.6, 0.6], [1 - 1.2, 1 + 1.2], color=lm.CORAL, lw=1.0)
        white_halo(label(ax, (0.12, 3.2), "slope $2$\nat the wall", color=lm.CORAL, size=7, ha="left"))
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.3, 4.6)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(ttl, fontsize=8.5, loc="left")
    ax.text(0, -1.55, f"$x^*={xs:g}$, $\\mu^*={mu:g}$", fontsize=7.5, ha="center")
    ax.set_xlabel("")
axes[0].text(1.1, 4.0, "feasible\n$x\\geq 0$", fontsize=7, color="#1f6e37", ha="center")
fig.subplots_adjust(wspace=0.12, bottom=0.25)
lm.save(fig, __file__, "ch06_relu")
