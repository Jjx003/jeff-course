"""Ch06: PPO's clipped objective for one sample, as a function of the ratio
rho = pi_theta(a|s) / pi_old(a|s), for a positive and a negative advantage
(epsilon = 0.2). Dashed: the unclipped rho * A. Shaded: where the clipped
objective is flat, so the sample contributes no gradient.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

eps = 0.2
rho = np.linspace(0, 2, 801)
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15), sharey=False)
fig.subplots_adjust(wspace=0.38)
for ax, A, title in ((axes[0], 1.0, "(a) good action, $\\hat{A} > 0$"),
                     (axes[1], -1.0, "(b) bad action, $\\hat{A} < 0$")):
    Lc = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
    if A > 0:
        ax.axvspan(1 + eps, 2, color=lm.GOLD, alpha=0.16, lw=0)
        ax.text(1.6, -0.25 if A > 0 else 0.25, "flat: no\nmore push", fontsize=7, ha="center",
                color="#9A7A1A")
    else:
        ax.axvspan(0, 1 - eps, color=lm.GOLD, alpha=0.16, lw=0)
        ax.text(0.4, -1.6, "flat: no\nmore push", fontsize=7, ha="center", color="#9A7A1A")
    ax.plot(rho, rho * A, color="#AAAAAA", lw=1.0, ls=(0, (4, 2)))
    ax.plot(rho, Lc, color=lm.ACCENT, lw=2.0)
    ax.axvline(1, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)))
    ax.plot([1], [A], "o", color=lm.INK, ms=3.5, zorder=5)
    ax.set_xticks([0, 1 - eps, 1 + eps, 2])
    ax.set_xticklabels(["0", "$1-\\varepsilon$", "$1+\\varepsilon$", "2"], fontsize=7.5)
    ax.set_xlim(0, 2)
    ax.set_xlabel("ratio $\\rho$")
    ax.set_title(title, fontsize=8.5, loc="left")
axes[0].set_ylim(-0.4, 2.1); axes[1].set_ylim(-2.1, 0.4)
axes[0].set_ylabel("clipped objective")
lm.annotate(axes[0], "$\\rho = 1$\n(old policy)", xy=(0.98, 1.0), xytext=(0.15, 1.45))
lm.annotate(axes[1], "$\\rho = 1$\n(old policy)", xy=(1.02, -1.0), xytext=(1.15, -0.2))
axes[0].text(1.25, 1.75, "$\\rho\\hat{A}$", color="#999999", fontsize=8)
axes[1].text(1.3, -1.85, "$\\rho\\hat{A}$", color="#999999", fontsize=8)
lm.save(fig, __file__, "ch06_clip")
