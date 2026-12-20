"""Chapter 6: transposed convolution.

ch06_tconv: (a) a 1D transposed convolution with stride 2 and kernel
(1/2, 1, 1/2) applied to z = (1, 2, 3): each input stamps a scaled copy of
the kernel into the output, two cells further along each time, and
overlapping stamps add, giving (0.5, 1, 1.5, 2, 2.5, 3, 1.5);
(b), (c) how many stamps land on each output pixel when a 4x4 input of ones
goes through a 2D stride-2 transposed convolution with an all-ones kernel of
size 3 (uneven: checkerboard) or 4 (even in the interior).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

lm.setup(accent="AF601A")


def tconv1d(z, k, S):
    out = np.zeros(S * (len(z) - 1) + len(k))
    for i, zi in enumerate(z):
        out[S * i:S * i + len(k)] += zi * k
    return out


def tconv2d(Z, Kmat, S):
    n, K = Z.shape[0], Kmat.shape[0]
    out = np.zeros((S * (n - 1) + K,) * 2)
    for i in range(n):
        for j in range(Z.shape[1]):
            out[S * i:S * i + K, S * j:S * j + K] += Z[i, j] * Kmat
    return out


z = np.array([1.0, 2.0, 3.0]); k = np.array([0.5, 1.0, 0.5])
y = tconv1d(z, k, 2)
print("1D:", y)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.45))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.28, wspace=0.25)
ax = fig.add_subplot(gs[0, :])
ax.set_aspect("equal"); ax.axis("off")
cols = [lm.BLUE, lm.GREEN, lm.PURPLE]


def cell(x, yy, txt, fc, ec="white", lw=1.0, fs=8, tc=lm.INK):
    ax.add_patch(Rectangle((x, yy), 1, 1, fc=fc, ec=ec, lw=lw))
    if txt is not None:
        ax.text(x + 0.5, yy + 0.5, txt, ha="center", va="center", fontsize=fs, color=tc)


def fmt(v):
    return f"{v:g}"


# input
for i, zi in enumerate(z):
    cell(0.0 + 1.15 * i, 3.0, fmt(zi), cols[i] + "55", ec=cols[i], lw=1.0)
ax.text(1.7, 2.45, "input $\\mathbf{z}$", ha="center", va="center", fontsize=8)
for j, kj in enumerate(k):
    cell(0.55 + j, 0.2, fmt(kj), "#EFE7DE", ec="#B9A58F", lw=0.8)
ax.text(2.05, -0.2, "kernel", ha="center", fontsize=8)
X0 = 6.0
for i, zi in enumerate(z):
    for j, kj in enumerate(k):
        cell(X0 + 2 * i + j, 3.0 - 1.05 * i, fmt(zi * kj), cols[i] + "40", ec=cols[i], lw=0.8, fs=7.5)
    ax.text(X0 - 0.25, 3.5 - 1.05 * i, f"${fmt(zi)}\\times$kernel", ha="right", va="center",
            fontsize=7.5, color=cols[i])
    ax.add_patch(FancyArrowPatch((1.15 * i + 0.5, 3.0), (X0 - 2.0, 3.5 - 1.05 * i),
                                 arrowstyle="-", color=cols[i], lw=0.0, alpha=0))
ax.plot([X0 - 0.1, X0 + 7.1], [0.75, 0.75], color="#888888", lw=0.8)
ax.text(X0 + 7.25, 0.75, "sum", fontsize=7.5, va="center", color="#888888")
for j, v in enumerate(y):
    cell(X0 + j, -0.5, fmt(v), lm.ACCENT + "38", ec=lm.ACCENT, lw=1.0)
ax.text(X0 - 0.25, 0.0, "output", ha="right", va="center", fontsize=8, color=lm.ACCENT)
ax.set_xlim(-0.2, 14.0); ax.set_ylim(-0.7, 4.6)
ax.text(-0.2, 4.55, "(a) stride 2, kernel $(\\frac{1}{2}, 1, \\frac{1}{2})$: stamp, shift by 2, add",
        fontsize=8.5)

Z = np.ones((4, 4))
for c, K in enumerate([3, 4]):
    ax = fig.add_subplot(gs[1, c])
    O = tconv2d(Z, np.ones((K, K)), 2)
    print("K", K, "unique counts", np.unique(O))
    im = ax.imshow(O, cmap=lm.cmap(), vmin=0, vmax=4, interpolation="nearest")
    for (r, q), v in np.ndenumerate(O):
        ax.text(q, r, f"{v:g}", ha="center", va="center", fontsize=7,
                color="white" if v >= 3 else lm.INK)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"({'bc'[c]}) kernel {K}$\\times${K}, stride 2", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch06_tconv")
