"""Chapter 1 pixel figures.

ch01_shift_puzzle : a digit, the same digit shifted 3 pixels, and its nearest
                    other digit; Euclidean distances in pixel space.
                    Digits are font-rendered (synthetic stand-ins for MNIST).
ch01_tensor       : a real photograph (matplotlib's public-domain sample image
                    of Grace Hopper) as a grid of numbers and as three channels.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.cbook as cbook
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle, ConnectionPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="AF601A")
INKMAP = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#10202E"])


def render(ch, S=28, font="TeX Gyre Heros", size=64, weight="bold"):
    """Render character `ch` as an S x S array in [0, 1] (1 = ink)."""
    px = S * 3
    fig = Figure(figsize=(1, 1), dpi=px)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5, 0.5, ch, color="white", fontsize=size, family=font,
             weight=weight, ha="center", va="center")
    canvas.draw()
    a = np.asarray(canvas.buffer_rgba())[:, :, 0].astype(float) / 255
    return a.reshape(S, 3, S, 3).mean(axis=(1, 3))


def shift_right(img, s):
    out = np.zeros_like(img)
    out[:, s:] = img[:, :-s]
    assert np.allclose(img[:, -s:], 0)  # nothing falls off the edge
    return out


def fig_shift_puzzle():
    three = render("3")
    moved = shift_right(three, 3)
    d_shift = np.linalg.norm(three - moved)
    others = {c: np.linalg.norm(three - render(c)) for c in "0124567 89".replace(" ", "")}
    nearest = min(others, key=others.get)
    print("shift distance %.2f; others:" % d_shift,
          {k: round(v, 2) for k, v in sorted(others.items(), key=lambda t: t[1])})
    assert d_shift > max(others.values())

    fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.85))
    w = 0.22
    hfrac = w * lm.WIDTHS["text"] / 1.85
    xs = [0.02, 0.39, 0.76]
    imgs = [moved, three, render(nearest)]
    labels = ["(a) the 3, moved 3 pixels right", "(b) a 3", "(c) a different digit"]
    for k, (x, im, lab) in enumerate(zip(xs, imgs, labels)):
        ax = fig.add_axes([x, 0.20, w, hfrac])
        ax.imshow(im, cmap=INKMAP, vmin=0, vmax=1, interpolation="nearest")
        if k == 0:   # ghost of the original position
            ax.contour(three, levels=[0.5], colors=[lm.CORAL], linewidths=0.7,
                       linestyles="--", alpha=0.9)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
        ax.text(0.5, -0.06, lab, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, color=lm.INK)
    def link(a0, a1, text, color):
        y = 0.20 + hfrac / 2
        x0 = xs[a0] - 0.012 if a0 > a1 else xs[a0] + w + 0.012
        x1 = xs[a1] + w + 0.012 if a0 > a1 else xs[a1] - 0.012
        fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                       arrowstyle="<|-|>", mutation_scale=9, color=color, lw=1.1))
        fig.text((x0 + x1) / 2, y + 0.04, text, ha="center", va="bottom",
                 fontsize=8.5, color=color)
    link(1, 0, f"distance {d_shift:.1f}", lm.CORAL)
    link(1, 2, f"distance {others[nearest]:.1f}", lm.BLUE)
    lm.save(fig, __file__, "ch01_shift_puzzle")


def load_photo():
    path = cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)
    return mpimg.imread(path)  # uint8, (600, 512, 3)


def fig_tensor():
    rgb = load_photo()
    H, W, _ = rgb.shape
    grey = np.round(rgb @ np.array([0.299, 0.587, 0.114])).astype(int)

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    # (a) photo with zoom box
    axA = fig.add_axes([0.0, 0.06, 0.25, 0.86])
    axA.imshow(rgb)
    r0, c0, n = 172, 186, 8      # zoom window: forehead meets glasses frame
    axA.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, ec=lm.GOLD, lw=1.3))
    axA.set_xticks([]); axA.set_yticks([])
    for s in axA.spines.values():
        s.set_visible(False)
    axA.set_title("(a) a photo, $600\\times512$ pixels", fontsize=8, pad=3)

    # (b) zoomed grey values
    axB = fig.add_axes([0.30, 0.06, 0.25, 0.86])
    patch = grey[r0:r0 + n, c0:c0 + n]
    axB.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for i in range(n):
        for j in range(n):
            v = patch[i, j]
            axB.text(j, i, str(v), ha="center", va="center", fontsize=6.3,
                     color="white" if v < 120 else "#222222")
    axB.set_xticks([]); axB.set_yticks([])
    for s in axB.spines.values():
        s.set_color(lm.GOLD); s.set_linewidth(1.3)
    axB.set_title("(b) zoom: an $8\\times8$ grid of numbers", fontsize=8, pad=3)
    for (xa, ya), (xb, yb) in [((c0 + n - 0.5, r0 - 0.5), (-0.5, -0.5)),
                               ((c0 + n - 0.5, r0 + n - 0.5), (-0.5, n - 0.5))]:
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "data",
                                       axesA=axA, axesB=axB, color=lm.GOLD, lw=0.7))

    # (c) three channels, stacked in perspective (red in front)
    names = ["red", "green", "blue"]
    cols = ["#C0392B", "#27AE60", "#2471A3"]
    pw, ph, dx, dy = 0.165, 0.50, 0.055, 0.115
    x0, y0 = 0.63, 0.05
    for k in [2, 1, 0]:
        cm = LinearSegmentedColormap.from_list("c", ["#000000", cols[k]])
        ax = fig.add_axes([x0 + dx * k, y0 + dy * k, pw, ph])
        ax.imshow(rgb[:, :, k], cmap=cm, vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("white"); sp.set_linewidth(0.8)
        fig.text(x0 + dx * k + pw + 0.006, y0 + dy * k + 0.005, names[k],
                 fontsize=7.5, color=cols[k], ha="left", va="bottom")
    fig.text(0.785, 0.86, "(c) three channels: $3\\times600\\times512$", fontsize=8,
             ha="center", va="center")
    lm.save(fig, __file__, "ch01_tensor")
    return grey, (r0, c0, n)


if __name__ == "__main__":
    fig_shift_puzzle()
    fig_tensor()
