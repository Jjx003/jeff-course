"""Chapter 2: output-size arithmetic.

ch02_border_counts: how many output positions use each input pixel, for a 3x3
    filter on an 8x8 image, without padding and with one ring of zero padding.
ch02_pad_stride: 1-D strips showing every placement of a width-3 filter under
    different padding/stride settings, computed from the formula itself.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

lm.setup(accent="AF601A")


# ------------------------------------------------------------ border counts
def usage(H, K, P, S=1):
    """count[r, c] = number of filter placements that cover real pixel (r, c)."""
    Hp = H + 2 * P
    O = (Hp - K) // S + 1
    cnt = np.zeros((Hp, Hp), int)
    for i in range(O):
        for j in range(O):
            cnt[i * S:i * S + K, j * S:j * S + K] += 1
    return cnt[P:P + H, P:P + H], O


fig, axes = plt.subplots(1, 2, figsize=(3.9, 2.25))
cm = lm.cmap("accent")
for ax, P, title in zip(axes, [0, 1], ["(a) no padding\n$6\\times6$ outputs",
                                       "(b) zero padding, $P=1$\n$8\\times8$ outputs"]):
    cnt, O = usage(8, 3, P)
    ax.imshow(cnt, cmap=cm, vmin=0, vmax=11)
    for r in range(8):
        for c in range(8):
            ax.text(c, r, str(cnt[r, c]), ha="center", va="center", fontsize=7.5,
                    color="white" if cnt[r, c] >= 7 else lm.INK)
    for k in range(9):
        ax.plot([k - .5, k - .5], [-.5, 7.5], color="white", lw=0.8)
        ax.plot([-.5, 7.5], [k - .5, k - .5], color="white", lw=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)
fig.subplots_adjust(wspace=0.12)
lm.save(fig, __file__, "ch02_border_counts")


# ------------------------------------------------------------ pad / stride strips
def strip(ax, N, K, P, S, label):
    Np = N + 2 * P
    O = (Np - K) // S + 1
    cw = 1.0
    x0 = -P  # padded cells occupy x in [-P, 0) and [N, N+P)
    top = 0.0
    covered = np.zeros(Np, bool)
    for i in range(O):
        covered[i * S:i * S + K] = True
    for t in range(Np):
        x = x0 + t
        real = P <= t < P + N
        if real:
            fc = "#FFFFFF"
            ec = "#666666"
            if not covered[t]:
                fc = lm.CORAL + "33"; ec = lm.CORAL
        else:
            fc = "#E6E6E6"; ec = "#AAAAAA"
        ax.add_patch(Rectangle((x, top), cw, 0.8, fc=fc, ec=ec, lw=0.7,
                               hatch=None))
        ax.text(x + 0.5, top + 0.4, f"$x_{t - P}$" if real else "0", ha="center",
                va="center", fontsize=9, color=lm.INK if real else "#888888")
    # placements
    gap = 0.30
    for i in range(O):
        s = x0 + i * S
        y = top - 0.35 - gap * (i + 1)
        ax.add_patch(FancyBboxPatch((s + 0.12, y), K - 0.24, 0.22,
                                    boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=lm.ACCENT + "40", ec=lm.ACCENT, lw=0.8))
    ybot = top - 0.35 - gap * (7 + 1) - 0.55
    # outputs, each under the centre of its placement
    for i in range(O):
        cx = x0 + i * S + K / 2
        ax.add_patch(Rectangle((cx - 0.4, ybot), 0.8, 0.6, fc=lm.ACCENT + "26",
                               ec=lm.ACCENT, lw=0.8))
        ax.text(cx, ybot + 0.3, f"$y_{i}$", ha="center", va="center", fontsize=9)
        y_pl = top - 0.35 - gap * (i + 1)
        ax.plot([cx, cx], [y_pl, ybot + 0.6], color=lm.ACCENT, lw=0.5, alpha=0.5)
    ax.text(x0 - 0.3, top + 0.4, "input", ha="right", va="center", fontsize=8.5, color="#555555")
    ax.text(x0 - 0.3, ybot + 0.3, "output", ha="right", va="center", fontsize=8.5, color="#555555")
    ax.set_title(label + rf":   $\lfloor({N}+{2*P}-{K})/{S}\rfloor+1={O}$", fontsize=8.5, loc="left")
    if not covered[P:P + N].all():
        miss = np.where(~covered[P:P + N])[0][0]
        lm.annotate(ax, "never visited", xy=(miss + 0.5, top + 0.85),
                    xytext=(miss - 3.6, top + 1.0), color=lm.CORAL)
    ax.set_xlim(-3.3, 9.4)
    ax.set_ylim(ybot - 0.1, top + 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    return ybot


fig, axes = plt.subplots(2, 2, figsize=(lm.WIDTHS["wide"], 3.2))
strip(axes[0, 0], 7, 3, 0, 1, "(a) $N=7,\\ K=3,\\ P=0,\\ S=1$")
strip(axes[0, 1], 7, 3, 1, 1, "(b) $N=7,\\ K=3,\\ P=1,\\ S=1$  ")
strip(axes[1, 0], 7, 3, 1, 2, "(c) $N=7,\\ K=3,\\ P=1,\\ S=2$")
strip(axes[1, 1], 8, 3, 0, 2, "(d) $N=8,\\ K=3,\\ P=0,\\ S=2$")
fig.subplots_adjust(wspace=0.04, hspace=0.10, left=0.0, right=1.0, top=0.97, bottom=0.0)
lm.save(fig, __file__, "ch02_pad_stride")
