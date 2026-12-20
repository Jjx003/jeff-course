"""Chapter 1: the Markov property. One frame of a Pong-like game does not
say which way the ball is moving; two consecutive frames do."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.75))
fig.subplots_adjust(wspace=0.08, left=0.0, right=1.0, top=0.86, bottom=0.0)
ball = np.array([5.0, 2.6])
vel = np.array([1.55, -0.6])        # the true (hidden) velocity per frame


def court(ax):
    ax.add_patch(FancyBboxPatch((0, 0), 10, 5, boxstyle="round,pad=0,rounding_size=0.3",
                                fc="#F4F6F8", ec="#C9CED4", lw=0.8))
    ax.plot([5, 5], [0.2, 4.8], color="#C9CED4", lw=0.8, ls=(0, (2, 2)), zorder=0.5)
    ax.add_patch(FancyBboxPatch((0.5, 1.6), 0.28, 1.4, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=lm.GRAY, ec="none"))
    ax.add_patch(FancyBboxPatch((9.22, 2.3), 0.28, 1.4, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=lm.GRAY, ec="none"))
    ax.set_xlim(-0.1, 10.1); ax.set_ylim(-0.1, 5.1); ax.set_aspect("equal"); ax.axis("off")


ax = axes[0]
court(ax)
for ang in np.deg2rad([20, 160, 200, 335]):
    d = np.array([np.cos(ang), np.sin(ang)])
    ax.add_patch(FancyArrowPatch(ball + 0.35 * d, ball + 1.5 * d, arrowstyle="-|>",
                                 mutation_scale=8, color=lm.GRAY, lw=0.9, ls=(0, (2, 1.5))))
    ax.text(*(ball + 1.85 * d), "?", ha="center", va="center", fontsize=9, color=lm.CORAL)
ax.add_patch(Circle(ball, 0.25, fc=ACC, ec="none"))
ax.set_title("(a) one frame: where is it going?", fontsize=8.5, pad=3)

ax = axes[1]
court(ax)
prev = ball - vel
ax.add_patch(Circle(prev - vel, 0.25, fc=ACC, ec="none", alpha=0.12))
ax.add_patch(Circle(prev, 0.25, fc=ACC, ec="none", alpha=0.35))
ax.add_patch(Circle(ball, 0.25, fc=ACC, ec="none"))
ax.add_patch(FancyArrowPatch(ball + 0.3 * vel / np.linalg.norm(vel), ball + vel - 0.3 * vel / np.linalg.norm(vel),
                             arrowstyle="-|>", mutation_scale=9, color=ACC, lw=1.2))
ax.add_patch(Circle(ball + vel, 0.25, fc="none", ec=ACC, lw=0.9, ls=(0, (2, 1.5))))
ax.text(prev[0] - 0.1, prev[1] + 0.55, "$t-1$", fontsize=7.5, ha="center", color=lm.INK)
ax.text(ball[0] + 0.05, ball[1] + 0.55, "$t$", fontsize=7.5, ha="center", color=lm.INK)
ax.text(*(ball + vel + np.array([0.15, 0.45])), "$t+1$", fontsize=7.5, ha="center", color=ACC)
ax.text(*(ball + vel + np.array([0.3, -0.75])), "predictable", fontsize=7.5,
        ha="center", color=ACC)
ax.set_title("(b) two frames: velocity revealed", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch01_markov")
