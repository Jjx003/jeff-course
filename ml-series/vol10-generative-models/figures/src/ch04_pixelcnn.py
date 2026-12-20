"""Chapter 4: PixelCNN's masked convolutions and the blind spot (Figure ch04_pixelcnn).

(a) mask A (first layer: excludes the centre pixel), (b) mask B (later layers:
may use the centre, which by then holds only information from earlier pixels),
both 3x3.  (c) the set of input pixels that the output at the marked pixel
depends on after one mask-A layer and four mask-B layers, computed by
composing the masks' offset sets; pixels that come earlier in raster order
and lie within the same distance but are never reached form the blind spot.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="C2185B")

A = np.zeros((3, 3), int); A[0, :] = 1; A[1, 0] = 1
B = A.copy(); B[1, 1] = 1


def offsets(M):
    return {(i - 1, j - 1) for i in range(3) for j in range(3) if M[i, j]}


dep = offsets(A)
for _ in range(4):
    dep = {(a + c, b + d) for (a, b) in dep for (c, d) in offsets(B)}
R = 5            # 5 layers of 3x3: reach 5 pixels in every direction
ideal = {(i, j) for i in range(-R, 1) for j in range(-R, R + 1) if i < 0 or j < 0}
blind = ideal - dep
print("seen", len(dep), "ideal", len(ideal), "blind", len(blind))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 3.0], wspace=0.22)
PALE = "#F4EEF1"


def draw_mask(ax, M, title):
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((j, 2 - i), 1, 1, fc=lm.ACCENT if M[i, j] else "white",
                                   ec="#999999", lw=0.6, alpha=0.85 if M[i, j] else 1))
            ax.text(j + 0.5, 2.5 - i, str(M[i, j]), ha="center", va="center",
                    fontsize=9, color="white" if M[i, j] else "#888888")
    ax.add_patch(Rectangle((1, 1), 1, 1, fill=False, ec=lm.INK, lw=1.6))
    ax.set_xlim(-0.1, 3.1); ax.set_ylim(-0.1, 3.1); ax.set_aspect("equal")
    ax.axis("off"); ax.set_title(title, fontsize=8.5, pad=3)


draw_mask(fig.add_subplot(gs[0]), A, "(a) mask A")
draw_mask(fig.add_subplot(gs[1]), B, "(b) mask B")

ax = fig.add_subplot(gs[2])
W = 6
for i in range(-W, 2):
    for j in range(-W, W + 1):
        if (i, j) in dep:
            fc = lm.ACCENT; al = 0.8
        elif (i, j) in blind:
            fc = lm.GOLD; al = 0.75
        elif i < 0 or (i == 0 and j < 0):
            fc = PALE; al = 1
        else:
            fc = "white"; al = 1
        ax.add_patch(Rectangle((j, -i), 1, 1, fc=fc, ec="#BBBBBB", lw=0.4, alpha=al))
ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec=lm.INK, lw=1.6))
ax.text(0.5, 0.5, "?", ha="center", va="center", fontsize=8, color=lm.INK)
ax.set_xlim(-W - 0.1, W + 1.1); ax.set_ylim(-1.1, W + 1.1); ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(c) what the output can see after 5 layers", fontsize=8.5, pad=3)
ax.text(-2.0, 3.5, "seen", color="white", fontsize=9, ha="center", va="center",
        weight="bold")
lm.annotate(ax, "blind\nspot", xy=(4.6, 3.2), xytext=(W + 1.6, 4.2), color=lm.WARN)
lm.annotate(ax, "earlier,\nout of\nreach", xy=(6.5, 1.5), xytext=(W + 1.6, 0.2),
            color="#8E7B85")
lm.save(fig, __file__, "ch04_pixelcnn")
