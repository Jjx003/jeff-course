"""Chapter 6: the YOLO (v1) output grid on the synthetic street scene.

ch06_yolo: (a) a 7x7 grid over the image; the cell containing each object's
box centre is responsible for that object (centres computed from the true
boxes); (b) the 30 numbers one cell predicts: two boxes (x, y, w, h,
confidence) and 20 class probabilities, as in Redmon et al. (2016) for
PASCAL VOC.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ch06_scene import scene, draw_box

lm.setup(accent="AF601A")
rgb, sem, inst, boxes = scene(640, 480)
S = 7
cw, ch = 640 / S, 480 / S
gcols = [lm.CORAL, lm.BLUE, lm.PURPLE, lm.GREEN]

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95),
                         gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.08))
ax = axes[0]
ax.imshow(rgb * 0.55 + 0.45, interpolation="lanczos")
for i in range(S + 1):
    ax.plot([i * cw, i * cw], [0, 480], color="white", lw=0.8)
    ax.plot([0, 640], [i * ch, i * ch], color="white", lw=0.8)
for b, c in zip(boxes, gcols):
    x1, y1, x2, y2 = b[1:]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    col, row = int(cx // cw), int(cy // ch)
    print(b[0], "centre", (cx, cy), "cell (row, col)", (row, col))
    ax.add_patch(Rectangle((col * cw, row * ch), cw, ch, fc=c, alpha=0.38, lw=0))
    draw_box(ax, (x1, y1, x2, y2), c, None, lw=1.0, ls=(0, (2.5, 1.5)))
    ax.plot(cx, cy, "o", color=c, mec="white", mew=0.7, ms=4)
ax.set_xlim(0, 640); ax.set_ylim(480, 0)
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("(a) the cell holding a centre is responsible", fontsize=8, loc="left", pad=3)

ax = axes[1]
ax.set_aspect("equal"); ax.axis("off")
names = ["$x$", "$y$", "$w$", "$h$", "$c$"]
y0 = 0
groups = [("box 1", lm.ACCENT), ("box 2", lm.GOLD)]
for g, (gname, gc) in enumerate(groups):
    for j in range(5):
        ax.add_patch(Rectangle((j, -g * 1.6), 1, 1, fc=gc + "40", ec=gc, lw=0.8))
        ax.text(j + 0.5, -g * 1.6 + 0.5, names[j], ha="center", va="center", fontsize=7.5)
    ax.text(5.3, -g * 1.6 + 0.5, gname, va="center", fontsize=7.5, color=gc)
for j in range(20):
    r, q = divmod(j, 10)
    ax.add_patch(Rectangle((q * 0.7, -3.6 - r * 0.8), 0.7, 0.7, fc=lm.BLUE + "30", ec=lm.BLUE, lw=0.6))
ax.text(0.0, -5.6, "20 class probabilities", fontsize=7.5, color=lm.BLUE)
ax.text(0.0, 1.6, "$2\\times5 + 20 = 30$ numbers per cell", fontsize=7.5)
ax.text(0.0, -6.7, "$7\\times7\\times30 = 1{,}470$ outputs", fontsize=7.5, color=lm.INK)
ax.set_xlim(-0.2, 7.6); ax.set_ylim(-7.1, 2.3)
ax.set_title("(b) one cell's prediction", fontsize=8, loc="left", pad=3)
lm.save(fig, __file__, "ch06_yolo")
