"""Chapter 8: data as tensors.

Produces
  ch08_image_tensor.pdf  a small synthetic colour picture, its three colour
                         channels (the third axis of an (H, W, 3) array), and
                         a batch of such pictures (a 4-axis array)
  ch08_distances.pdf     all pairwise distances of 60 points computed with one
                         broadcasting expression; the clusters appear as
                         dark blocks in the distance table
All data are synthetic (drawn by formula, seeded NumPy random numbers).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="1A5276")
H, W = 36, 48


def scene(sun_x, sun_y, hill_phase, hill_h, sky_shift=0.0):
    """A tiny synthetic landscape, values in [0, 1], shape (H, W, 3)."""
    yy, xx = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    t = np.clip(yy * 1.15 + sky_shift, 0, 1)                 # 0 top -> 1 horizon
    sky = (np.stack([0.20 + 0.75 * t, 0.35 + 0.35 * t, 0.75 - 0.35 * t], -1))
    img = sky.copy()
    d = np.hypot((xx - sun_x) * W / H, yy - sun_y)
    sun = np.clip(1.4 - d / 0.11, 0, 1)[..., None]
    img = img * (1 - sun) + np.array([1.0, 0.86, 0.35]) * sun
    hill = 1 - hill_h + 0.07 * np.sin(2 * np.pi * (xx * 1.3 + hill_phase))
    land = (yy > hill)[..., None]
    shade = 0.75 + 0.25 * (1 - yy)[..., None]
    img = np.where(land, np.array([0.22, 0.55, 0.28]) * shade, img)
    return np.clip(img, 0, 1)


def channel_cmap(rgb):
    return LinearSegmentedColormap.from_list("c", ["#000000", rgb])


def fig_image_tensor():
    img = scene(0.7, 0.33, 0.1, 0.35)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
    # (a) the picture
    ax = fig.add_axes([0.0, 0.08, 0.25, 0.78])
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) a picture, $36\\times48$ pixels", fontsize=8.5)

    # (b) the three channels as a stack of sheets
    ax = fig.add_axes([0.28, 0.0, 0.33, 0.92])
    ax.set_xlim(-0.6, 2.25); ax.set_ylim(-0.75, 1.62); ax.set_aspect("equal")
    ax.axis("off")
    names = ["red", "green", "blue"]
    cols = ["#E4572E", "#3BA55C", "#2E86AB"]
    w, h = 1.2, 0.9
    for k in (2, 1, 0):                          # draw back to front
        off = np.array([0.32, 0.27]) * k
        ext = [off[0], off[0] + w, off[1], off[1] + h]
        ax.imshow(img[..., k], cmap=channel_cmap(cols[k]), vmin=0, vmax=1,
                  extent=ext, interpolation="nearest", zorder=10 - k)
        ax.plot([ext[0], ext[1], ext[1], ext[0], ext[0]],
                [ext[2], ext[2], ext[3], ext[3], ext[2]], color="white",
                lw=1.2, zorder=10 - k)
        ax.text(ext[0] + 0.05, ext[3] - 0.035, names[k], fontsize=7.5,
                color="white", ha="left", va="top", zorder=20)
    # axis arrows
    kw = dict(arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7))
    ax.annotate("", xy=(1.2, -0.12), xytext=(0.0, -0.12), **kw)
    ax.text(0.6, -0.2, "width $W$ (axis 1)", ha="center", va="top", fontsize=7.5)
    ax.annotate("", xy=(-0.12, 0.0), xytext=(-0.12, 0.9), **kw)
    ax.text(-0.2, 0.45, "height $H$\n(axis 0)", ha="right", va="center",
            fontsize=7.5)
    ax.annotate("", xy=(1.30 + 0.64, 0.0 + 0.54), xytext=(1.30, 0.0), **kw)
    ax.text(1.72, 0.18, "channel\n(axis 2)", ha="left", va="center",
            fontsize=7.5)
    ax.text(0.85, 1.5, "(b) shape (36, 48, 3)", ha="center", va="center",
            fontsize=8.5)

    # (c) a batch of four pictures
    ax = fig.add_axes([0.62, 0.0, 0.38, 0.92])
    ax.set_xlim(-0.1, 4.25); ax.set_ylim(-0.75, 1.62); ax.set_aspect("equal")
    ax.axis("off")
    params = [(0.25, 0.25, 0.4, 0.30), (0.75, 0.45, 0.0, 0.42),
              (0.45, 0.20, 0.7, 0.25), (0.15, 0.50, 0.3, 0.38)]
    sw, sh = 0.8, 0.6
    for b, p in enumerate(params):
        im = scene(*p, sky_shift=0.05 * b)
        x0 = 0.05 + b * 1.05
        for k in (2, 1, 0):
            off = np.array([0.1, 0.085]) * k
            ext = [x0 + off[0], x0 + off[0] + sw, 0.1 + off[1], 0.1 + off[1] + sh]
            if k == 0:
                ax.imshow(im, extent=ext, interpolation="nearest", zorder=10)
            else:
                ax.imshow(im[..., k], cmap=channel_cmap(cols[k]), vmin=0,
                          vmax=1, extent=ext, interpolation="nearest",
                          zorder=10 - k)
            ax.plot([ext[0], ext[1], ext[1], ext[0], ext[0]],
                    [ext[2], ext[2], ext[3], ext[3], ext[2]], color="white",
                    lw=0.8, zorder=10 - k)
        ax.text(x0 + 0.5, -0.05, f"image {b}", ha="center", va="top",
                fontsize=7.5)
    ax.annotate("", xy=(4.15, -0.42), xytext=(0.05, -0.42), **kw)
    ax.text(2.1, -0.5, "batch (axis 0)", ha="center", va="top", fontsize=7.5)
    ax.text(2.1, 1.5, "(c) shape (4, 36, 48, 3)", ha="center", va="center",
            fontsize=8.5)
    lm.save(fig, __file__, "ch08_image_tensor")


def fig_distances():
    rng = np.random.default_rng(8)
    centres = np.array([[-2.0, -0.6], [1.8, -1.2], [0.2, 1.9]])
    cols = [lm.BLUE, lm.CORAL, lm.GREEN]
    sizes = [24, 16, 20]
    X = np.vstack([c + 0.55 * rng.standard_normal((n, 2))
                   for c, n in zip(centres, sizes)])
    lab = np.repeat([0, 1, 2], sizes)
    # the one-line broadcast: (N,1,2) - (1,N,2) -> (N,N,2)
    diff = X[:, None, :] - X[None, :, :]
    Dm = np.sqrt((diff ** 2).sum(axis=-1))
    # check against the expanded form of Chapter 2
    sq = (X ** 2).sum(1)
    D2 = sq[:, None] - 2 * X @ X.T + sq[None, :]
    assert np.allclose(Dm ** 2, D2)

    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.2),
                             gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.35))
    ax = axes[0]
    for j in range(3):
        m = lab == j
        ax.scatter(X[m, 0], X[m, 1], s=16, color=cols[j], edgecolor="white",
                   lw=0.4, zorder=3)
    i0, i1 = 3, 30
    ax.plot(X[[i0, i1], 0], X[[i0, i1], 1], color=lm.GRAY, lw=0.8, ls="--",
            zorder=2)
    mid = (X[i0] + X[i1]) / 2
    lm.annotate(ax, f"$\\Delta_{{{i0},{i1}}} = {Dm[i0, i1]:.1f}$", xy=mid,
                xytext=mid + np.array([0.2, -1.9]), color=lm.GRAY)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) 60 points in the plane", fontsize=8.5)

    ax = axes[1]
    imh = ax.imshow(Dm, cmap=lm.cmap("accent").reversed(), interpolation="nearest")
    edges = np.cumsum(sizes)[:-1] - 0.5
    for e in edges:
        ax.axhline(e, color="white", lw=0.8); ax.axvline(e, color="white", lw=0.8)
    for j, (s0, n) in enumerate(zip([0, 24, 40], sizes)):
        ax.add_patch(plt.Rectangle((-4.5, s0 - 0.5), 2.5, n, color=cols[j],
                                   clip_on=False))
        ax.add_patch(plt.Rectangle((s0 - 0.5, -4.5), n, 2.5, color=cols[j],
                                   clip_on=False))
    ax.set_xlim(-4.6, 59.5); ax.set_ylim(59.5, -4.6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(b) the $60\\times60$ table $\\Delta_{ij}$", fontsize=8.5)
    cb = fig.colorbar(imh, ax=ax, fraction=0.045, pad=0.03)
    cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
    cb.set_label("distance", fontsize=7.5)
    lm.save(fig, __file__, "ch08_distances")


if __name__ == "__main__":
    fig_image_tensor()
    fig_distances()
