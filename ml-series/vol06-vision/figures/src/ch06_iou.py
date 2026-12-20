"""Chapter 6: intersection over union.

ch06_iou: (a) pairs of equal squares shifted diagonally so that their IoU is
exactly 0.9, 0.7, 0.5, 0.3, 0.1 (shift fraction f = 1 - sqrt(2J/(1+J)));
(b) IoU of two equal squares against the shift, as a fraction of the side,
for a sideways shift (1-f)/(1+f) and a diagonal one (1-f)^2/(2-(1-f)^2);
(c) IoU of two concentric squares against their size ratio, 1/k^2.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

lm.setup(accent="AF601A")

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.15))
gs = fig.add_gridspec(2, 10, height_ratios=[1, 1.6], hspace=0.5, wspace=0.0)

GT = "#3A3F58"
for i, J in enumerate([0.9, 0.7, 0.5, 0.3, 0.1]):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
    f = 1 - np.sqrt(2 * J / (1 + J))
    ax.add_patch(Rectangle((f, f), 1 - f, 1 - f, fc=lm.ACCENT, alpha=0.22, lw=0))
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec=GT, lw=1.3))
    ax.add_patch(Rectangle((f, f), 1, 1, fc="none", ec=lm.ACCENT, lw=1.3))
    ax.set_xlim(-0.12, 1.7); ax.set_ylim(1.62, -0.32)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.94, -0.18, f"IoU $= {J}$", ha="center", fontsize=8,
            color=lm.ACCENT if J >= 0.5 else lm.INK)
    # check
    inter = (1 - f) ** 2
    assert abs(inter / (2 - inter) - J) < 1e-12
fig.text(0.075, 0.965, "(a) equal boxes, shifted diagonally:", fontsize=8.5)
fig.text(0.53, 0.965, "true box", fontsize=8.5, color=GT)
fig.text(0.66, 0.965, "prediction", fontsize=8.5, color=lm.ACCENT)

f = np.linspace(0, 1, 400)
ax = fig.add_subplot(gs[1, 0:5])
side = (1 - f) / (1 + f)
diag = (1 - f) ** 2 / (2 - (1 - f) ** 2)
ax.axhline(0.5, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.plot(f, side, color=lm.ACCENT)
ax.plot(f, diag, color=lm.BLUE)
ax.text(0.47, 0.42, "sideways", color=lm.ACCENT, fontsize=8)
ax.text(0.03, 0.12, "diagonal", color=lm.BLUE, fontsize=8)
ax.plot([1 / 3], [0.5], "o", color=lm.ACCENT, ms=3.5)
ax.plot([1 - np.sqrt(2 / 3)], [0.5], "o", color=lm.BLUE, ms=3.5)
lm.annotate(ax, "$f = 1/3$", (1 / 3, 0.5), (0.5, 0.7), color=lm.ACCENT)
lm.annotate(ax, "$f \\approx 0.18$", (1 - np.sqrt(2 / 3), 0.5), (0.27, 0.86), color=lm.BLUE)
ax.set_xlabel("shift $f$ (fraction of the side)")
ax.set_ylabel("IoU")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_title("(b) shifted", fontsize=8.5, loc="left")

ax = fig.add_subplot(gs[1, 6:10])
k = np.linspace(1, 3, 400)
ax.axhline(0.5, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.plot(k, 1 / k ** 2, color=lm.GREEN)
ax.plot([np.sqrt(2)], [0.5], "o", color=lm.GREEN, ms=3.5)
lm.annotate(ax, "$k=\\sqrt{2}\\approx1.41$", (np.sqrt(2), 0.5), (1.7, 0.75), color=lm.GREEN)
ax.set_xlabel("size ratio $k$ (side of big / small)")
ax.set_xlim(1, 3); ax.set_ylim(0, 1.02)
ax.set_title("(c) one box inside the other", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_iou")
