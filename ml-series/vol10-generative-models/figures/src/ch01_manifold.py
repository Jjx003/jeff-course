"""Chapter 1: the manifold hypothesis, seen in pixel space.

Digit images are rendered from fonts (a synthetic stand-in for handwritten
digits such as MNIST; seeded), 28 x 28 pixels, ink values in [0, 1].

ch01_pixels: five rows of images.
  (1) uniformly random pixels;  (2) rendered digits;
  (3) samples from the best model that treats pixels as independent coins
      (each pixel ~ Bernoulli(mean ink of that pixel over 2,000 digits));
  (4) a straight line in pixel space from a "3" to the same "3" rotated by
      90 degrees: (1 - t) x_A + t x_B;
  (5) a path along the data: the "3" rotated by 90 t degrees.
ch01_loop: one "4" rotated through 360 angles (1-degree steps) gives 360
  points in R^784.  (a) projected on the first two principal components they
  form a closed loop; (b) cumulative fraction of variance explained by the
  first k principal components.
"""
import sys, pathlib, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from scipy.ndimage import rotate
import lmstyle as lm

lm.setup(accent="C2185B")
INK = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#1E1420"])
FONTS = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif",
         "FreeSerif", "FreeSans", "TeX Gyre Heros", "TeX Gyre Pagella",
         "TeX Gyre Schola", "TeX Gyre Bonum", "TeX Gyre Termes", "TeX Gyre Adventor"]
S = 28


def render(ch, rng=None, size=64, rot=0.0, font="DejaVu Sans", weight="bold", dx=0.0, dy=0.0):
    px = S * 4
    fig = Figure(figsize=(1, 1), dpi=px)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("black")
    fig.text(0.5 + dx, 0.5 + dy, ch, color="white", fontsize=size, family=font,
             weight=weight, rotation=rot, ha="center", va="center")
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[:, :, 0].astype(float) / 255
    return a.reshape(S, 4, S, 4).mean(axis=(1, 3))


def random_digit(rng):
    return render(str(rng.integers(10)), size=rng.uniform(56, 70),
                  rot=rng.normal(0, 8), font=FONTS[rng.integers(len(FONTS))],
                  weight=["normal", "bold"][rng.integers(2)],
                  dx=rng.normal(0, 0.03), dy=rng.normal(0, 0.03))


def show(ax, img):
    ax.imshow(img, cmap=INK, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c8c8c8"); s.set_linewidth(0.5)


def fig_pixels():
    rng = np.random.default_rng(10)
    ncol = 8
    noise = rng.random((ncol, S, S))
    digits = [random_digit(rng) for _ in range(ncol)]
    train = np.array([random_digit(rng) for _ in range(2000)])
    mean = train.mean(0)
    indep = (rng.random((ncol, S, S)) < mean).astype(float)
    A = render("3", size=62)
    B = rotate(A, -90, reshape=False, order=1)
    ts = np.linspace(0, 1, ncol)
    line = [(1 - t) * A + t * B for t in ts]
    path = [np.clip(rotate(A, -90 * t, reshape=False, order=1), 0, 1) for t in ts]
    rows = [(noise, "random pixels"), (digits, "digits"),
            (indep, "independent\npixels"), (line, "straight line\nin pixel space"),
            (path, "path along\nthe data")]
    fig, axs = plt.subplots(len(rows), ncol, figsize=(lm.WIDTHS["text"], 3.05),
                            gridspec_kw=dict(wspace=0.08, hspace=0.12))
    for r, (imgs, lab) in enumerate(rows):
        for c in range(ncol):
            show(axs[r, c], imgs[c])
        axs[r, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=4, linespacing=1.0)
    for c in [0, ncol - 1]:
        pass
    lm.save(fig, __file__, "ch01_pixels")


def fig_loop():
    base = render("4", size=58, font="DejaVu Sans")
    angs = np.arange(360)
    X = np.array([np.clip(rotate(base, a, reshape=False, order=1), 0, 1).ravel() for a in angs])
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2 / (s ** 2).sum(); cum = np.cumsum(var)
    P = Xc @ Vt[:3].T
    k90, k99 = np.searchsorted(cum, 0.90) + 1, np.searchsorted(cum, 0.99) + 1
    print("PCs for 90%:", k90, "99%:", k99, "top-2 share:", cum[1])
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                            gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
    ax = axs[0]
    cmap = LinearSegmentedColormap.from_list("ang", [lm.BLUE, lm.PURPLE, lm.ACCENT, lm.GOLD, lm.BLUE])
    loop = np.vstack([P, P[:1]])
    for i in range(360):
        ax.plot(loop[i:i + 2, 0], loop[i:i + 2, 1], color=cmap(i / 360), lw=2.0, solid_capstyle="round")
    for a in range(0, 360, 45):
        img = X[a].reshape(S, S)
        oi = OffsetImage(img, cmap=INK, zoom=0.62, interpolation="nearest")
        v = P[a, :2]; d = v / np.linalg.norm(v)
        ab = AnnotationBbox(oi, v + 2.0 * d, frameon=True, pad=0.08,
                            bboxprops=dict(ec=cmap(a / 360), lw=0.9))
        ax.add_artist(ab)
        ax.plot(*v, "o", ms=3, color=cmap(a / 360), zorder=5)
        ax.text(*(v + (3.75 if a % 90 == 0 else 4.35) * d), f"{a}°", ha="center", va="center", fontsize=6.5, color="#666666")
    lim = np.abs(P[:, :2]).max() + 4.6
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("principal component 1", labelpad=2); ax.set_ylabel("principal component 2", labelpad=2)
    ax.set_title("(a) 360 images, one closed curve", fontsize=8.5, loc="left", pad=3)
    ax = axs[1]
    ks = np.arange(1, 81)
    ax.plot(ks, cum[:80], color=lm.ACCENT, lw=1.6)
    ax.axhline(0.9, color="#999999", lw=0.6, ls=":"); ax.axhline(0.99, color="#999999", lw=0.6, ls=":")
    ax.plot(k90, cum[k90 - 1], "o", ms=3.5, color=lm.ACCENT); ax.plot(k99, cum[k99 - 1], "o", ms=3.5, color=lm.ACCENT)
    ax.text(k90 + 2, cum[k90 - 1] - 0.07, f"{k90} components\nfor 90%", fontsize=7.5, va="top", linespacing=1.0)
    ax.text(k99 + 2, cum[k99 - 1] - 0.05, f"{k99} for 99%", fontsize=7.5, va="top")
    ax.set_xlabel("number of principal components $k$", labelpad=1)
    ax.set_ylabel("fraction of variance", labelpad=1)
    ax.set_ylim(0, 1.03); ax.set_xlim(0, 80)
    ax.set_title("(b) but a flat summary needs many directions", fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch01_loop")


fig_pixels()
fig_loop()
