"""Chapter 6: a synthetic street scene shared by several figures.

The scene is drawn from simple geometric shapes (no real photographs), so the
masks, boxes and class labels are exact. Other ch06 scripts import `scene()`.

Run directly, this script writes
ch06_tasks: the same scene seen by four tasks (classification, detection,
            semantic segmentation, instance segmentation).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Rectangle

lm.setup(accent="AF601A")

CLASSES = ["background", "car", "person", "tree"]
# flat class colours used for segmentation overlays
CLASS_COL = {1: lm.CORAL, 2: lm.PURPLE, 3: lm.GREEN}
INST_COLS = [lm.CORAL, lm.BLUE, lm.PURPLE, lm.GREEN, lm.GOLD]


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def scene(W=320, H=240):
    """Return rgb (H,W,3), semantic labels (H,W), instance ids (H,W) and a
    list of boxes (class_name, x1, y1, x2, y2) in pixel units (x right, y down).
    Geometry is defined on a 320 x 240 canvas and scaled."""
    s = W / 320.0
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    xx = (xx + 0.5) / s
    yy = (yy + 0.5) / s
    pts = np.c_[xx.ravel(), yy.ravel()]

    def poly(v):
        return Path(np.array(v, float)).contains_points(pts).reshape(H, W)

    def circ(cx, cy, r):
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r

    def rrect(x1, y1, x2, y2, r):
        m = (xx >= x1) & (xx <= x2) & (yy >= y1 + r) & (yy <= y2 - r)
        m |= (xx >= x1 + r) & (xx <= x2 - r) & (yy >= y1) & (yy <= y2)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            m |= circ(cx, cy, r)
        return m

    rgb = np.zeros((H, W, 3))
    # sky gradient and ground
    t = (yy / 240.0)[..., None]
    sky = (1 - t) * _hex("#CFE3F2") + t * _hex("#EEF4F8")
    rgb[:] = sky
    ground = yy > 138
    rgb[ground] = _hex("#C9C3B8")
    road = (yy > 150) & (yy < 232)
    rgb[road] = _hex("#8F9399")
    stripe = road & (np.abs(yy - 191) < 1.6) & ((xx % 40) < 22)
    rgb[stripe] = _hex("#F2EFE6")
    pave = (yy >= 138) & (yy <= 150)
    rgb[pave] = _hex("#D8D2C6")

    sem = np.zeros((H, W), int)
    inst = np.zeros((H, W), int)
    boxes = []

    def paint(mask, col):
        rgb[mask] = _hex(col)

    def register(mask, cls, k):
        sem[mask] = cls
        inst[mask] = k

    # tree (back, right)
    trunk = (xx > 262) & (xx < 272) & (yy > 92) & (yy < 146)
    canopy = circ(267, 70, 30) | circ(247, 88, 20) | circ(287, 86, 21) | circ(267, 50, 19)
    tree = trunk | canopy
    paint(trunk, "#7A5A3C")
    paint(canopy, "#4F9A5A")
    paint(canopy & circ(259, 60, 13), "#66AE6D")
    register(tree, 3, 4)

    def car(x0, y0, L, body, glass, k):
        # x0, y0: left end and bottom of the body; L: length
        h = 0.30 * L
        b = rrect(x0, y0 - h, x0 + L, y0, 0.07 * L)
        cab = poly([(x0 + 0.20 * L, y0 - h + 1), (x0 + 0.32 * L, y0 - h - 0.24 * L),
                    (x0 + 0.70 * L, y0 - h - 0.24 * L), (x0 + 0.84 * L, y0 - h + 1)])
        win = poly([(x0 + 0.26 * L, y0 - h - 0.01 * L), (x0 + 0.35 * L, y0 - h - 0.20 * L),
                    (x0 + 0.50 * L, y0 - h - 0.20 * L), (x0 + 0.50 * L, y0 - h - 0.01 * L)])
        win |= poly([(x0 + 0.54 * L, y0 - h - 0.01 * L), (x0 + 0.54 * L, y0 - h - 0.20 * L),
                     (x0 + 0.67 * L, y0 - h - 0.20 * L), (x0 + 0.77 * L, y0 - h - 0.01 * L)])
        r = 0.105 * L
        w1 = circ(x0 + 0.22 * L, y0, r)
        w2 = circ(x0 + 0.78 * L, y0, r)
        m = b | cab | w1 | w2
        paint(b | cab, body)
        paint(win, glass)
        paint(w1 | w2, "#2F2F33")
        paint(circ(x0 + 0.22 * L, y0, 0.45 * r) | circ(x0 + 0.78 * L, y0, 0.45 * r), "#B9BCC2")
        register(m, 1, k)

    # car 2 (further back, smaller, right) drawn first so car 1 / person occlude it
    car(178, 172, 92, "#3E78A8", "#BFD8EA", 2)
    # person (between the cars)
    head = circ(176, 112, 7.5)
    torso = rrect(167, 121, 185, 160, 6)
    legs = ((xx > 169) & (xx < 176) & (yy >= 156) & (yy < 190)) | \
           ((xx > 177) & (xx < 184) & (yy >= 156) & (yy < 190))
    paint(legs, "#3A3F58")
    paint(torso, "#7E5FA8")
    paint(head, "#E3B48F")
    paint(head & (yy < 109), "#4A3426")
    register(head | torso | legs, 2, 3)
    # car 1 (front, left, large)
    car(22, 206, 138, "#C8553D", "#F4D3C4", 1)

    for k, cls in [(1, "car"), (2, "car"), (3, "person"), (4, "tree")]:
        m = inst == k
        ys, xs = np.nonzero(m)
        boxes.append((cls, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return rgb, sem, inst, boxes


def overlay(rgb, labels, colmap, alpha=0.72):
    out = rgb.copy() * 0.55 + 0.45  # wash the photo out
    for k, c in colmap.items():
        m = labels == k
        out[m] = (1 - alpha) * out[m] + alpha * _hex(c)
    return out


def draw_box(ax, b, col, label=None, lw=1.4, fs=7, ls="-", where="top"):
    _, x1, y1, x2, y2 = b if len(b) == 5 else (None, *b)
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc="none", ec=col, lw=lw, ls=ls))
    if label:
        if where == "top":
            ax.text(x1 + 1, y1 - 2, label, color="white", fontsize=fs, va="bottom", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", fc=col, ec="none"))
        else:
            ax.text(x2 - 1, y2 + 2, label, color="white", fontsize=fs, va="top", ha="right",
                    bbox=dict(boxstyle="square,pad=0.15", fc=col, ec="none"))


if __name__ == "__main__":
    rgb, sem, inst, boxes = scene(640, 480)
    sc = 2.0
    fig, axes = plt.subplots(2, 2, figsize=(lm.WIDTHS["text"], 3.75),
                             gridspec_kw=dict(wspace=0.06, hspace=0.2))
    titles = ["(a) classification", "(b) object detection",
              "(c) semantic segmentation", "(d) instance segmentation"]
    for ax, ttl in zip(axes.ravel(), titles):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(ttl, fontsize=8.5, loc="left", pad=3)

    ax = axes[0, 0]
    ax.imshow(rgb, interpolation="lanczos")
    ax.text(10, 22, "car", color="white", fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc=lm.ACCENT, ec="none"))
    ax.text(320, 462, "one label for the whole image", fontsize=7, ha="center",
            color=lm.INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax = axes[0, 1]
    ax.imshow(rgb, interpolation="lanczos")
    bc = {"car": lm.CORAL, "person": lm.PURPLE, "tree": lm.GREEN}
    for i, b in enumerate(boxes):
        draw_box(ax, (b[1], b[2], b[3], b[4]), bc[b[0]], b[0], lw=1.3,
                 where="bottom" if i == 1 else "top")

    ax = axes[1, 0]
    ax.imshow(overlay(rgb, sem, CLASS_COL), interpolation="nearest")
    for k, name, xy in [(1, "car", (40, 300)), (2, "person", (338, 245)), (3, "tree", (495, 78))]:
        ax.text(*xy, name, color="white", fontsize=7.5, ha="left",
                bbox=dict(boxstyle="square,pad=0.15", fc=CLASS_COL[k], ec="none"))
    ax.text(320, 462, "both cars share one colour", fontsize=7, ha="center",
            color=lm.INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax = axes[1, 1]
    ax.imshow(overlay(rgb, inst, {1: lm.CORAL, 2: lm.BLUE, 3: lm.PURPLE, 4: lm.GREEN}),
              interpolation="nearest")
    for k, name, xy, c in [(1, "car 1", (40, 300), lm.CORAL), (2, "car 2", (470, 250), lm.BLUE),
                           (3, "person", (338, 205), lm.PURPLE), (4, "tree", (495, 78), lm.GREEN)]:
        ax.text(*xy, name, color="white", fontsize=7.5, ha="left",
                bbox=dict(boxstyle="square,pad=0.15", fc=c, ec="none"))
    ax.text(320, 462, "each object its own mask", fontsize=7, ha="center",
            color=lm.INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    for ax in axes.ravel():
        ax.set_xlim(0, 640); ax.set_ylim(480, 0)
    print("boxes (640x480):", boxes)
    lm.save(fig, __file__, "ch06_tasks")
