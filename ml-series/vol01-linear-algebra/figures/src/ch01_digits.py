"""Chapter 1 digit figures: flattening an image, interpolation and averages,
clusters of digit images, and random noise vs. a digit.

The digit images are rendered from fonts with random rotation, shift, size and
weight (a synthetic stand-in for handwritten digits; seeded, so reproducible).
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
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import LinearSegmentedColormap, Normalize

lm.setup(accent="1A5276")
INKMAP = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#10202E"])

FONTS = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif",
         "FreeSerif", "TeX Gyre Heros", "TeX Gyre Pagella", "TeX Gyre Schola",
         "TeX Gyre Bonum", "TeX Gyre Termes", "TeX Gyre Adventor"]


def render_digit(ch, rng, S=28):
    """Render character `ch` with random style; return S x S array in [0, 1]."""
    px = S * 3
    fig = Figure(figsize=(1, 1), dpi=px)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5 + rng.normal(0, 0.04), 0.5 + rng.normal(0, 0.04), ch,
             color="white", fontsize=rng.uniform(70, 92) * 64 / 64,
             family=FONTS[rng.integers(len(FONTS))],
             weight=["normal", "bold"][rng.integers(2)],
             rotation=rng.normal(0, 10), ha="center", va="center")
    canvas.draw()
    a = np.asarray(canvas.buffer_rgba())[:, :, 0].astype(float) / 255
    return a.reshape(S, 3, S, 3).mean(axis=(1, 3))


# ---------------------------------------------------------------- flatten
THREE = np.array([
    [0,  40, 190, 240, 230, 140,   0, 0],
    [0, 110,  90,  10,  70, 250,  60, 0],
    [0,   0,   0,   0,  80, 240,  40, 0],
    [0,   0,  50, 200, 255, 110,   0, 0],
    [0,   0,  20,  80, 150, 240,  50, 0],
    [0,   0,   0,   0,   0, 210, 130, 0],
    [0, 120,  60,  10,  70, 240, 100, 0],
    [0,  50, 210, 250, 220, 110,   0, 0]])


def fig_flatten():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
    axL = fig.add_axes([0.0, 0.08, 0.345, 0.9])
    axR = fig.add_axes([0.40, 0.0, 0.60, 1.0])
    axL.imshow(THREE, cmap=INKMAP, vmin=0, vmax=255, extent=(0, 8, 8, 0))
    for r in range(8):
        for c in range(8):
            v = THREE[r, c]
            axL.text(c + 0.5, r + 0.52, str(v), ha="center", va="center",
                     fontsize=7, color="white" if v > 120 else "#555555")
    for k in range(9):
        axL.plot([k, k], [0, 8], color="#BBBBBB", lw=0.4)
        axL.plot([0, 8], [k, k], color="#BBBBBB", lw=0.4)
    rowcols = [lm.ACCENT, lm.CORAL, lm.GREEN]
    for r, col in enumerate(rowcols):
        axL.add_patch(Rectangle((0.03, r + 0.03), 7.94, 0.94, fill=False,
                                ec=col, lw=1.6, zorder=5))
    axL.text(-0.25, 0.5, "row 1", ha="right", va="center", fontsize=7.5, color=rowcols[0])
    axL.text(-0.25, 1.5, "row 2", ha="right", va="center", fontsize=7.5, color=rowcols[1])
    axL.text(-0.25, 2.5, "row 3", ha="right", va="center", fontsize=7.5, color=rowcols[2])
    axL.set_xlim(-1.6, 8.05); axL.set_ylim(8.05, -0.05)
    axL.axis("off")

    # right: the vector as a long strip, wrapped in two lines of 32
    ax = axR
    ax.set_xlim(-0.5, 34.0); ax.set_ylim(-6.2, 3.2)
    ax.axis("off")
    flat = THREE.ravel()
    cell = 1.0
    for line in range(2):
        y0 = 1.2 - line * 3.3
        for j in range(32):
            i = line * 32 + j
            v = flat[i]
            ax.add_patch(Rectangle((j, y0), cell, 1.0, fc=INKMAP(v / 255),
                                   ec="#BBBBBB", lw=0.3))
        # row brackets
        for rr in range(4):
            r = line * 4 + rr
            col = rowcols[r] if r < 3 else "#9AA0A6"
            ax.plot([rr * 8 + 0.15, rr * 8 + 7.85], [y0 - 0.35, y0 - 0.35],
                    color=col, lw=1.6, solid_capstyle="butt")
            ax.text(rr * 8 + 4, y0 - 0.8, f"row {r+1}", ha="center", va="top",
                    fontsize=7, color=col)
    ax.text(0, 2.55, r"$x_1$", fontsize=8, ha="left", va="center")
    ax.text(32, 2.55, r"$x_{32}$", fontsize=8, ha="right", va="center")
    ax.text(0, 2.55 - 3.3, r"$x_{33}$", fontsize=8, ha="left", va="center")
    ax.text(32, 2.55 - 3.3, r"$x_{64}$", fontsize=8, ha="right", va="center")
    ax.text(16.5, -5.0,
            r"$\mathbf{x} = (0,\ 40,\ 190,\ 240,\ 230,\ 140,\ 0,\ 0,\ 0,\ 110,\ \ldots,\ 0)^{\mathsf{T}} \in \mathbb{R}^{64}$",
            ha="center", va="center", fontsize=9, color=lm.ACCENT)
    fig.text(0.381, 0.73, "flatten", fontsize=8, color=lm.GRAY, ha="center", va="bottom")
    fig.add_artist(FancyArrowPatch((0.35, 0.70), (0.412, 0.70), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=12, color=lm.GRAY, lw=1.2))
    lm.save(fig, __file__, "ch01_flatten")


# ------------------------------------------------- dataset of digit images
def make_dataset(chars, n_each, seed, S=28):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_each):
        for c in chars:
            X.append(render_digit(c, rng, S).ravel()); y.append(c)
    return np.array(X), np.array(y)


def fig_interpolate():
    rng = np.random.default_rng(7)
    a = render_digit("3", rng); b = render_digit("7", np.random.default_rng(11))
    ts = [0, 0.25, 0.5, 0.75, 1.0]
    X, y = make_dataset("0123456789", 200, seed=3)
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.45))
    w = 0.152; gap = (1 - 5 * w) / 4
    for k, t in enumerate(ts):
        ax = fig.add_axes([k * (w + gap), 0.50, w, w * 4.6 / 2.45])
        ax.imshow((1 - t) * a + t * b, cmap=INKMAP, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#CCCCCC"); s.set_linewidth(0.6)
        ax.set_xlabel(f"$t={t:g}$", fontsize=8, labelpad=2)
    fig.text(0.0, 0.985, r"(a) the straight line $(1-t)\,\mathbf{a} + t\,\mathbf{b}$ from a 3 to a 7",
             fontsize=8, va="top", color=lm.INK)
    w2 = 0.088; gap2 = (1 - 10 * w2) / 9
    for d in range(10):
        ax = fig.add_axes([d * (w2 + gap2), 0.02, w2, w2 * 4.6 / 2.45])
        m = X[y == str(d)].mean(axis=0).reshape(28, 28)
        ax.imshow(m, cmap=INKMAP, vmin=0, vmax=m.max())
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#CCCCCC"); s.set_linewidth(0.6)
    fig.text(0.0, 0.235, "(b) the average of 200 images of each digit",
             fontsize=8, va="bottom", color=lm.INK)
    lm.save(fig, __file__, "ch01_interpolate")


OFF = {"1": (1.9, 0.9), "2": (0.0, 1.5), "6": (0.0, 1.5)}


def fig_clusters():
    chars = "126"
    X, y = make_dataset(chars, 300, seed=1, S=16)
    # nearest-neighbour agreement in the full space vs the 2-D shadow
    def nn_agree(Z):
        d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        return (y[d.argmin(1)] == y).mean()
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:2].T
    print("NN agreement: full 256-D = %.3f, 2-D shadow = %.3f" % (nn_agree(X), nn_agree(Z)))
    fig, ax = lm.figure("text", aspect=0.72)
    cols = {"1": lm.CORAL, "2": lm.ACCENT, "6": lm.GREEN}
    for c in chars:
        P = Z[y == c]
        ax.scatter(P[:, 0], P[:, 1], s=7, color=cols[c], alpha=0.55, lw=0)
    # thumbnails for a few points, spread out so they don't pile up
    rng = np.random.default_rng(5)
    span = Z.max(0) - Z.min(0)
    chosen = []
    for c in chars:
        idx = rng.permutation(np.where(y == c)[0])
        got = 0
        for i in idx:
            if all(np.abs((Z[i] - Z[j]) / span).max() > 0.17 for j in chosen):
                chosen.append(i); got += 1
            if got == 2:
                break
    for i in chosen:
        im = OffsetImage(X[i].reshape(16, 16), cmap=INKMAP, zoom=1.15, norm=Normalize(0, 1))
        ab = AnnotationBbox(im, Z[i], frameon=True, pad=0.12,
                            bboxprops=dict(ec=cols[y[i]], lw=0.9))
        ax.add_artist(ab)
    # cluster labels
    for c in chars:
        m = Z[y == c].mean(0)
        sd = Z[y == c].std(0)
        off = OFF[c]
        ax.text(m[0] + off[0] * sd[0], m[1] + off[1] * sd[1] * 1.6,
                f"the {c}s", color=cols[c], fontsize=9, ha="center", va="center",
                fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("direction 1 (of 256)"); ax.set_ylabel("direction 2 (of 256)")
    ax.set_aspect("equal", adjustable="datalim")
    lm.save(fig, __file__, "ch01_digit_clusters")


def fig_noise():
    rng = np.random.default_rng(0)
    noise = rng.uniform(0, 1, (28, 28))
    d = render_digit("4", np.random.default_rng(2))
    fig = plt.figure(figsize=(lm.WIDTHS["margin"], 0.95))
    for k, (im, lab) in enumerate([(noise, "random point"), (d, "a digit")]):
        ax = fig.add_axes([k * 0.52, 0.2, 0.46, 0.8])
        ax.imshow(im, cmap=INKMAP, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#CCCCCC"); s.set_linewidth(0.6)
        ax.set_xlabel(lab, fontsize=7.5, labelpad=2)
    lm.save(fig, __file__, "ch01_noise_vs_digit")


if __name__ == "__main__":
    fig_flatten()
    fig_interpolate()
    fig_clusters()
    fig_noise()
