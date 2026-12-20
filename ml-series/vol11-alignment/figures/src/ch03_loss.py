"""Ch 3: the reward-model loss and its gradient weight.

Loss for one comparison as a function of the margin
Delta = r(x, y_w) - r(x, y_l): -log sigma(Delta) (softplus(-Delta)), and the
size of its gradient with respect to Delta, 1 - sigma(Delta). Dots mark the
two cases of the chapter's worked example (Delta = -0.5 and Delta = 3).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda z: 1 / (1 + np.exp(-z))
d = np.linspace(-4, 5, 500)
loss = np.log1p(np.exp(-d))
w = 1 - sig(d)
fig, ax = lm.figure("text", aspect=0.48)
ax.axvspan(-4, 0, color=lm.CORAL, alpha=0.06, lw=0)
ax.text(-3.85, 4.15, "model prefers the loser", fontsize=7.5, color=lm.CORAL)
ax.text(0.15, 4.15, "model prefers the winner", fontsize=7.5, color=lm.ACCENT)
ax.plot(d, loss, color=lm.ACCENT, lw=1.9)
ax.plot(d, w, color=lm.PURPLE, lw=1.6, ls=(0, (4, 1.5)))
ax.plot(d, -d, color=lm.GRAY, lw=0.6, ls=":")
ax.text(-1.55, 1.12, "$-\\Delta$", fontsize=7.5, color=lm.GRAY)
ax.text(-2.45, 3.15, "loss $-\\log\\sigma(\\Delta)$", color=lm.ACCENT, fontsize=8.5, ha="left")
ax.text(-3.9, 0.22, "gradient weight $1-\\sigma(\\Delta)$", color=lm.PURPLE, fontsize=8.5)
for D in (-0.5, 3.0):
    ax.scatter([D, D], [np.log1p(np.exp(-D)), 1 - sig(D)], s=16,
               color=[lm.ACCENT, lm.PURPLE], zorder=4, edgecolor="white", lw=0.6)
lm.annotate(ax, "already right by a wide margin:\nloss 0.05, almost no push",
            xy=(3.0, 0.06), xytext=(2.2, 2.7), color=lm.INK)
lm.annotate(ax, "wrong way round:\nloss 0.97, strong push", xy=(-0.5, 0.974),
            xytext=(0.45, 1.5), color=lm.INK)
ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
ax.set_xlim(-4, 5)
ax.set_ylim(-0.1, 4.5)
ax.set_xlabel("margin $\\Delta = r_{\\phi}(x, y_w) - r_{\\phi}(x, y_l)$")
ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=0)
lm.save(fig, __file__, "ch03_loss")
