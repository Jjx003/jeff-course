"""Chapter 6 (margin): the Dice score against IoU for the same pair of
regions, Dice = 2J / (1 + J). Dice is never below IoU; they agree only at 0
and 1."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="AF601A")
J = np.linspace(0, 1, 300)
fig, ax = lm.figure("margin", aspect=0.95)
ax.plot(J, J, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.plot(J, 2 * J / (1 + J), color=lm.ACCENT, lw=1.6)
ax.plot([0.25], [0.4], "o", color=lm.ACCENT, ms=3)
ax.text(0.29, 0.35, "$(0.25,\\ 0.4)$", fontsize=8, color=lm.ACCENT, va="top")
ax.text(0.33, 0.78, "Dice", color=lm.ACCENT, fontsize=8.5)
ax.text(0.68, 0.55, "IoU", color=lm.GRAY, fontsize=8.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.tick_params(labelsize=8)
ax.set_xlabel("IoU", fontsize=8.5); ax.set_ylabel("score", fontsize=8.5)
lm.save(fig, __file__, "ch06_dice")
