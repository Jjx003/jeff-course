"""Chapter 1: two activation functions and their derivatives.
(a) the sigmoid and sigma' = sigma(1 - sigma), peaking at 1/4;
(b) ReLU and its derivative, a step that is undefined at 0."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")
sig = lambda z: 1 / (1 + np.exp(-z))
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.4))

ax = fig.add_axes([0.05, 0.14, 0.43, 0.72])
z = np.linspace(-6, 6, 400)
ax.plot(z, sig(z), color=lm.ACCENT, lw=1.8)
ax.plot(z, sig(z) * (1 - sig(z)), color=lm.CORAL, lw=1.6)
ax.axhline(0.25, color=lm.CORAL, lw=0.6, ls=(0, (2, 2)))
ax.axhline(1, color="#DDDDDD", lw=0.6, zorder=0)
ax.text(3.2, 0.88, r"$\sigma(z)$", color=lm.ACCENT, fontsize=9)
ax.text(1.6, 0.31, r"$\sigma'(z)=\sigma(z)\,(1-\sigma(z))$", color=lm.CORAL, fontsize=8)
ax.text(-5.9, 0.27, r"peak $\frac{1}{4}$", color=lm.CORAL, fontsize=7.8)
lm.annotate(ax, "flat tails:\nslope near 0", xy=(-4.6, 0.012), xytext=(-5.8, 0.48), color=lm.GRAY)
ax.set_xlim(-6, 6); ax.set_ylim(-0.03, 1.08)
ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_yticks([0, 0.25, 0.5, 1])
ax.set_yticklabels(["0", "0.25", "0.5", "1"])
ax.set_xlabel(r"$z$", labelpad=1)
fig.text(0.05, 0.97, "(a) sigmoid and its derivative", fontsize=8.5, va="top")

ax = fig.add_axes([0.56, 0.14, 0.43, 0.72])
z = np.linspace(-2, 2, 5)
ax.plot([-2, 0, 2], [0, 0, 2], color=lm.ACCENT, lw=1.8)
ax.plot([-2, 0], [0.0, 0.0], color=lm.CORAL, lw=1.6, ls=(0, (1, 0)), alpha=0)
ax.plot([-2, -0.03], [-0.02, -0.02], color=lm.CORAL, lw=1.6)
ax.plot([0.03, 2], [1, 1], color=lm.CORAL, lw=1.6)
ax.scatter([0, 0], [-0.02, 1], s=20, facecolor="white", edgecolor=lm.CORAL, lw=1.2, zorder=5)
ax.text(1.05, 1.55, r"$\mathrm{ReLU}(z)=\max(0,z)$", color=lm.ACCENT, fontsize=8, ha="right")
ax.text(1.3, 1.07, r"derivative $=1$", color=lm.CORAL, fontsize=8, va="bottom")
ax.text(-1.95, 0.1, r"derivative $=0$", color=lm.CORAL, fontsize=8)
lm.annotate(ax, "undefined at 0\n(software picks 0)", xy=(0.0, 0.5), xytext=(-1.85, 0.62),
            color=lm.GRAY)
ax.plot([0, 0], [0.06, 0.94], color=lm.GRAY, lw=0.6, ls=(0, (1.5, 1.5)))
ax.set_xlim(-2, 2); ax.set_ylim(-0.12, 2.05)
ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([0, 1, 2])
ax.set_xlabel(r"$z$", labelpad=1)
fig.text(0.56, 0.97, "(b) ReLU and its derivative", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch01_activations")
