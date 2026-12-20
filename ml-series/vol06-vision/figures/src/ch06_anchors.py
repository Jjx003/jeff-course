"""Chapter 6: anchors on the synthetic street scene.

ch06_anchors: (a) the 9 anchors (3 sizes x 3 aspect ratios) at one position
of a stride-32 grid on a 640x480 image; (b) every anchor labelled the way the
Faster R-CNN region proposal network labels them: positive if IoU >= 0.7 with
some true box (or the best anchor for a true box), negative if its best IoU is
below 0.3, ignored otherwise. Counts are computed, printed and drawn.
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
gt = np.array([b[1:] for b in boxes], float)
names = [b[0] for b in boxes]
gcols = [lm.CORAL, lm.BLUE, lm.PURPLE, lm.GREEN]

S = 32
sizes = [64, 128, 256]
ratios = [0.5, 1.0, 2.0]  # height / width
cy, cx = np.mgrid[0:480 // S, 0:640 // S]
cx = (cx.ravel() + 0.5) * S
cy = (cy.ravel() + 0.5) * S
A = []
for x, y in zip(cx, cy):
    for s in sizes:
        for r in ratios:
            w = s / np.sqrt(r); h = s * np.sqrt(r)
            A.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
A = np.array(A)


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


M = iou_matrix(A, gt)
best = M.max(1); arg = M.argmax(1)
pos = best >= 0.7
for j in range(len(gt)):          # the best anchor for each true box is positive too
    pos[np.argmax(M[:, j])] = True
neg = (best < 0.3) & ~pos
ign = ~pos & ~neg
print("anchors", len(A), "positive", pos.sum(), "negative", neg.sum(), "ignored", ign.sum())
for j in range(len(gt)):
    print(names[j], "best IoU %.2f" % M[:, j].max(), "n_pos", (pos & (arg == j)).sum())

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95),
                         gridspec_kw=dict(wspace=0.05))
for ax, wash in zip(axes, (0.62, 0.4)):
    ax.imshow(rgb * (1 - wash) + wash, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(0, 640); ax.set_ylim(480, 0)

ax = axes[0]
for x in range(0, 641, S):
    ax.plot([x, x], [0, 480], color="white", lw=0.4, alpha=0.9)
for y in range(0, 481, S):
    ax.plot([0, 640], [y, y], color="white", lw=0.4, alpha=0.9)
i0 = np.argmin((cx - 176) ** 2 + (cy - 336) ** 2)
px, py = cx[i0], cy[i0]
ax.add_patch(Rectangle((px - S / 2, py - S / 2), S, S, fc=lm.ACCENT, alpha=0.5, lw=0))
scol = {64: lm.GOLD, 128: lm.ACCENT, 256: lm.BLUE}
for k in range(9):
    a = A[9 * i0 + k]
    s = sizes[k // 3]
    ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1], fc="none",
                           ec=scol[s], lw=1.25))
ax.plot(px, py, "o", color="white", ms=2.5, mec=lm.INK, mew=0.5)
ax.text(10, 10, "sizes: 64  128  256  px", ha="left", va="top", fontsize=7, color="white",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for txt, dx, col in [("sizes:", 0, lm.INK), ("64", 22, scol[64]), ("128", 34, scol[128]),
                     ("256", 51, scol[256]), ("px", 65, lm.INK)]:
    ax.annotate(txt, (10, 10), xytext=(dx, 0), textcoords="offset points", ha="left",
                va="top", fontsize=7, color=col,
                fontweight="bold" if col not in (lm.INK,) else "normal")
ax.set_title("(a) 9 anchors at one grid cell", fontsize=8.5, loc="left", pad=3)

ax = axes[1]
for j in range(len(gt)):
    idx = np.nonzero(pos & (arg == j))[0]
    for i in idx:
        a = A[i]
        ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1], fc="none",
                               ec=gcols[j], lw=1.3))
    draw_box(ax, gt[j], "#2B2B2B", None, lw=0.8, ls=(0, (2.5, 1.5)))
ax.set_title("(b) positive anchors; true boxes dashed", fontsize=8.5, loc="left", pad=3)
ax.text(10, 10, f"{pos.sum()} positive, {ign.sum()} ignored,\n{neg.sum():,} negative (of {len(A):,})",
        ha="left", va="top", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
lm.save(fig, __file__, "ch06_anchors")
