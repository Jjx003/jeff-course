"""Chapter 6: non-max suppression on the synthetic street scene.

ch06_nms: a simulated detector's raw output (boxes jittered around the true
boxes, scored higher the better they fit, plus a few low-scoring strays;
seeded RNG), then greedy per-class NMS with IoU threshold 0.5, run for real:
(a) raw boxes, (b) the first round (top box kept, its overlaps removed),
(c) the final output.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ch06_scene import scene

lm.setup(accent="AF601A")
rng = np.random.default_rng(6)
rgb, sem, inst, boxes = scene(640, 480)
gt = np.array([b[1:] for b in boxes], float)
gcls = [b[0] for b in boxes]
ccol = {"car": lm.CORAL, "person": lm.PURPLE, "tree": lm.GREEN}


def iou(box, others):
    x1 = np.maximum(box[0], others[:, 0]); y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2]); y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(others) - inter)


def nms(boxes, scores, thresh=0.5):
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) < thresh]
    return np.array(keep)


B, Sc, C = [], [], []
for g, c in zip(gt, gcls):
    w, h = g[2] - g[0], g[3] - g[1]
    for _ in range(9):
        d = rng.normal(0, 0.09, 4) * np.array([w, h, w, h])
        b = g + d
        q = iou(g, b[None])[0]
        B.append(b); Sc.append(np.clip(0.35 + 0.6 * q + rng.normal(0, 0.04), 0.05, 0.99)); C.append(c)
# a few strays
for b, c in [((120, 120, 220, 200), "car"), ((560, 300, 630, 420), "person"), ((250, 60, 330, 140), "tree")]:
    B.append(np.array(b, float)); Sc.append(rng.uniform(0.2, 0.35)); C.append(c)
B = np.array(B); Sc = np.array(Sc); C = np.array(C)

keep_all = []
first_round = {}
for c in ccol:
    idx = np.nonzero(C == c)[0]
    k = idx[nms(B[idx], Sc[idx])]
    keep_all += list(k)
    top = idx[np.argmax(Sc[idx])]
    sup = idx[(iou(B[top], B[idx]) >= 0.5) & (idx != top)]
    first_round[c] = (top, sup)
keep_all = np.array(keep_all)
print("raw boxes", len(B), "kept", len(keep_all))
for i in keep_all:
    print(C[i], "%.2f" % Sc[i], "best IoU with truth %.2f" % iou(B[i], gt).max())

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.75),
                         gridspec_kw=dict(wspace=0.04))
for ax in axes:
    ax.imshow(rgb * 0.6 + 0.4, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(0, 640); ax.set_ylim(480, 0)


def rect(ax, b, col, lw=0.8, alpha=1.0, ls="-"):
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc="none", ec=col,
                           lw=lw, alpha=alpha, ls=ls))


ax = axes[0]
for b, s, c in zip(B, Sc, C):
    rect(ax, b, ccol[c], lw=0.45 + 0.9 * s, alpha=0.25 + 0.75 * s)
ax.set_title(f"(a) raw output: {len(B)} boxes", fontsize=8.5, loc="left", pad=3)

ax = axes[1]
for c, (top, sup) in first_round.items():
    others = [i for i in np.nonzero(C == c)[0] if i != top and i not in sup]
    for i in others:
        rect(ax, B[i], ccol[c], lw=0.6, alpha=0.6)
    for i in sup:
        rect(ax, B[i], "#9A9A9A", lw=0.5, alpha=0.7, ls=(0, (2, 1.5)))
    rect(ax, B[top], ccol[c], lw=1.8)
ax.set_title("(b) round 1 of NMS", fontsize=8.5, loc="left", pad=3)

ax = axes[2]
for i in keep_all:
    strong = Sc[i] >= 0.5
    rect(ax, B[i], ccol[C[i]], lw=1.5 if strong else 0.8, ls="-" if strong else (0, (2, 1.5)))
    lab = f"{Sc[i]:.2f}"
    if C[i] == "car" and B[i][0] > 350:      # second car: label below, to avoid the person's
        ax.text(B[i][2] - 2, B[i][3] + 3, lab, color="white", fontsize=6.5, va="top", ha="right",
                bbox=dict(boxstyle="square,pad=0.12", fc=ccol[C[i]], ec="none"))
    else:
        ax.text(B[i][0] + 2, B[i][1] - 3, lab, color="white" if strong else ccol[C[i]],
                fontsize=6.5, va="bottom",
                bbox=dict(boxstyle="square,pad=0.12", fc=ccol[C[i]] if strong else "white",
                          ec="none", alpha=1 if strong else 0.8))
ax.set_title(f"(c) after NMS: {len(keep_all)} boxes", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch06_nms")
