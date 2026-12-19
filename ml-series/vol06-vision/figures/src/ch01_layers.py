"""Chapter 1: convolution as a layer.

ch01_equivariance : shift-then-filter equals filter-then-shift for a
                    convolution, but not for a filter whose weights depend on
                    position. Scene: font-rendered digits (synthetic).
ch01_toeplitz     : the weight matrices of a dense layer, a 1D convolution and
                    a 2D convolution, with tied weights coloured alike.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, to_rgb

lm.setup(accent="AF601A")
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
SOBEL_Y = SOBEL_X.T.copy()
EDGE = LinearSegmentedColormap.from_list("e", ["#FFFFFF", "#1B1B1B"])
INK = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#10202E"])


def xcorr2d_same(X, K):
    """Cross-correlation with zero padding so the output has X's shape."""
    kh, kw = K.shape
    P = np.pad(X, ((kh // 2,) * 2, (kw // 2,) * 2))
    H, W = X.shape
    Y = np.zeros((H, W))
    for a in range(kh):
        for b in range(kw):
            Y += K[a, b] * P[a:a + H, b:b + W]
    return Y


def render_scene(H=44, W=110):
    px = 3
    fig = Figure(figsize=(W / 40, H / 40), dpi=40 * px)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.16, 0.47, "3", color="white", fontsize=56,
             family="TeX Gyre Heros", weight="bold", ha="center", va="center")
    canvas.draw()
    a = np.asarray(canvas.buffer_rgba())[:, :, 0].astype(float) / 255
    a = a[: H * px, : W * px]
    return a.reshape(H, px, W, px).mean(axis=(1, 3))


def shift(X, s):
    Y = np.zeros_like(X)
    Y[:, s:] = X[:, :-s]
    return Y


def edges(X):
    return np.hypot(xcorr2d_same(X, SOBEL_X), xcorr2d_same(X, SOBEL_Y))


def pos_dependent(X):
    """A filter whose weights change with position: vertical-edge detector on
    the left, horizontal-edge detector on the right, blended in between."""
    H, W = X.shape
    t = np.clip((np.arange(W) - 0.45 * W) / (0.1 * W), 0, 1)[None, :]
    return np.abs((1 - t) * xcorr2d_same(X, SOBEL_X) + t * xcorr2d_same(X, SOBEL_Y))


def fig_equivariance():
    X = render_scene()
    assert np.allclose(X[:, -52:], 0) and np.allclose(X[:2], 0) and np.allclose(X[-2:], 0)
    s = 50
    A, B = edges(shift(X, s)), shift(edges(X), s)
    print("conv: max |F(SX) - S(FX)| =", np.abs(A - B).max())
    C, D = pos_dependent(shift(X, s)), shift(pos_dependent(X), s)
    print("pos-dependent: max diff =", np.abs(C - D).max(), "rel", np.abs(C - D).sum() / np.abs(D).sum())

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
    iw, ih = 0.205, 0.205 * (44 / 110) * 6.4 / 2.6
    pos = {"X": (0.02, 0.56), "SX": (0.335, 0.56), "FX": (0.02, 0.10), "FSX": (0.335, 0.10)}
    ims = {"X": (X, INK, 1), "SX": (shift(X, s), INK, 1),
           "FX": (edges(X), EDGE, 3.5), "FSX": (A, EDGE, 3.5)}
    labels = {"X": "image", "SX": "shifted image", "FX": "filtered image",
              "FSX": "filter(shift) = shift(filter)"}
    for k, (x, y) in pos.items():
        ax = fig.add_axes([x, y, iw, ih])
        M, cm, vmax = ims[k]
        ax.imshow(M, cmap=cm, vmin=0, vmax=vmax, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
        ax.text(0.5, 1.04, labels[k], transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7.5)
    def arrow(p0, p1, text, ha="center", off=(0, 0.035)):
        fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure,
                       arrowstyle="-|>", mutation_scale=10, color=lm.ACCENT, lw=1.1))
        fig.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text,
                 ha=ha, va="center", fontsize=7.5, color=lm.ACCENT)
    yT, yB = 0.56 + ih / 2, 0.10 + ih / 2
    arrow((0.02 + iw + 0.01, yT), (0.335 - 0.01, yT), "shift")
    arrow((0.02 + iw + 0.01, yB), (0.335 - 0.01, yB), "shift")
    arrow((0.02 + iw / 2, 0.555), (0.02 + iw / 2, 0.10 + ih + 0.09), "convolve", ha="left",
          off=(0.01, 0))
    arrow((0.335 + iw / 2, 0.555), (0.335 + iw / 2, 0.10 + ih + 0.09), "convolve", ha="left",
          off=(0.01, 0))
    fig.text(0.29, 0.88, "(a) a convolution: both routes agree", ha="center",
             va="top", fontsize=8.5)
    # (b) position-dependent filter
    xb = 0.66
    fig.text(xb + 0.165, 0.88, "(b) position-dependent weights: they don't",
             ha="center", va="top", fontsize=8.5)
    for (y, M, lab) in [(0.56, D, "filter, then shift"), (0.10, C, "shift, then filter")]:
        ax = fig.add_axes([xb + 0.06, y, iw * 1.0, ih])
        ax.imshow(M, cmap=EDGE, vmin=0, vmax=3.0, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
        ax.text(0.5, 1.04, lab, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5)
    fig.text(xb + 0.06 + iw / 2, 0.10 + ih + 0.075, r"$\neq$", ha="center",
             va="center", fontsize=13, color=lm.CORAL)
    lm.save(fig, __file__, "ch01_equivariance")


# ------------------------------------------------------------ Toeplitz
PAL = ["#E4572E", "#2E86AB", "#3BA55C", "#7768AE", "#E1A729", "#AF601A",
       "#17A2B8", "#C2185B", "#6D7B8D"]


def draw_matrix(ax, M, title, colors=None, labels=None, fs=6.5):
    """M holds integer codes: -1 = zero (blank); k >= 0 = colour/label k."""
    R, C = M.shape
    for i in range(R):
        for j in range(C):
            v = M[i, j]
            if v >= 0:
                fc = colors[v] if colors is not None else v
                ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc=fc, ec="white", lw=0.6))
                if labels is not None:
                    ax.text(j + 0.5, -i - 0.5, labels[v], ha="center", va="center",
                            fontsize=fs, color="white")
            else:
                ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc="#F4F4F4", ec="white", lw=0.6))
    ax.set_xlim(-0.1, C + 0.1); ax.set_ylim(-R - 0.1, 0.1)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8, pad=4)


def fig_toeplitz():
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.3))
    # (a) dense 6 x 8
    axA = fig.add_axes([0.0, 0.52, 0.42, 0.40])
    R, C = 6, 8
    M = np.arange(R * C).reshape(R, C)
    base = LinearSegmentedColormap.from_list("d", ["#F3D9C2", "#AF601A", "#5A2E0A"])
    cols = [base(x) for x in rng.uniform(0.1, 0.95, R * C)]
    draw_matrix(axA, M, "(a) dense layer: 48 weights", colors=cols)
    # (b) 1D conv, kernel (a, b, c), valid: output 6 from input 8
    axB = fig.add_axes([0.54, 0.52, 0.42, 0.40])
    M = -np.ones((R, C), int)
    for i in range(R):
        for m in range(3):
            M[i, i + m] = m
    draw_matrix(axB, M, "(b) 1D convolution: 3 weights", colors=PAL[:3],
                labels=["$k_0$", "$k_1$", "$k_2$"])
    # (c) 2D conv: 4x4 image (16) -> 2x2 output (4), 3x3 kernel
    axC = fig.add_axes([0.0, 0.02, 0.80, 0.34])
    M = -np.ones((4, 16), int)
    for oi in range(2):
        for oj in range(2):
            r = oi * 2 + oj
            for a in range(3):
                for b in range(3):
                    M[r, (oi + a) * 4 + (oj + b)] = a * 3 + b
    draw_matrix(axC, M, "", colors=PAL)
    for j in range(4):
        axC.plot([4 * j + 0.05, 4 * j + 3.95], [0.35, 0.35], color=lm.GRAY, lw=1.0,
                 solid_capstyle="butt")
        axC.text(4 * j + 2, 0.5, f"image row {j}", ha="center", va="bottom", fontsize=6.5,
                 color=lm.GRAY)
    fig.text(0.40, 0.445, "(c) 2D convolution, $4\\times4$ image $\\to$ $2\\times2$ output: 9 weights",
             ha="center", va="center", fontsize=8)
    axK = fig.add_axes([0.84, 0.06, 0.15, 0.24])
    draw_matrix(axK, np.arange(9).reshape(3, 3), "", colors=PAL,
                labels=[f"$k_{{{a}{b}}}$" for a in range(3) for b in range(3)], fs=6)
    axK.text(1.5, 0.25, "kernel", ha="center", va="bottom", fontsize=7, color=lm.GRAY)
    lm.save(fig, __file__, "ch01_toeplitz")


if __name__ == "__main__":
    fig_equivariance()
    fig_toeplitz()
