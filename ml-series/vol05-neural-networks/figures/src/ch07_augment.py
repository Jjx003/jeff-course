"""Chapter 7: data augmentation, one training image at a time.
A synthetic stand-in for a handwritten digit (a font-rendered "7" on a 28x28
grid, not real MNIST data) and seven transformed copies. Six keep the label;
the mirror image does not, for digits."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from scipy import ndimage
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="283593")
plt = lm.plt


def glyph(ch, size=28):
    """Render a character with the series font onto a size x size grid in [0, 1]."""
    f = plt.figure(figsize=(1, 1), dpi=size * 4)
    f.text(0.5, 0.47, ch, ha="center", va="center", fontsize=70, family="serif", weight="bold")
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., 0].astype(float)
    plt.close(f)
    img = 1 - img / 255.0
    img = img.reshape(size, 4, size, 4).mean(axis=(1, 3))
    return np.clip(img / img.max(), 0, 1)


rng = np.random.default_rng(4)
x = glyph("7")


def elastic(img, alpha=4.5, sigma=3.0):
    dx = ndimage.gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha * 3
    dy = ndimage.gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha * 3
    yy, xx = np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), indexing="ij")
    return ndimage.map_coordinates(img, [yy + dy, xx + dx], order=1)


def zoom_keep(img, z):
    out = ndimage.zoom(img, z, order=1)
    s = img.shape[0]
    if out.shape[0] < s:
        p = (s - out.shape[0]) // 2
        canvas = np.zeros_like(img); canvas[p:p + out.shape[0], p:p + out.shape[1]] = out
        return canvas
    p = (out.shape[0] - s) // 2
    return out[p:p + s, p:p + s]


cut = x.copy(); cut[9:17, 13:21] = 0
noisy = np.clip(x + rng.normal(0, 0.25, x.shape), 0, 1)
tiles = [
    (x, "original", True),
    (ndimage.shift(x, (2, -3), order=1), "shift", True),
    (ndimage.rotate(x, 15, reshape=False, order=1), "rotate $15^\\circ$", True),
    (zoom_keep(x, 0.8), "shrink", True),
    (elastic(x), "elastic warp", True),
    (noisy, "pixel noise", True),
    (cut, "cutout", True),
    (x[:, ::-1], "mirror", False),
]
cm = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", lm.ACCENT])
fig, axes = plt.subplots(1, 8, figsize=(lm.WIDTHS["wide"], 1.25))
for ax, (img, name, ok) in zip(axes, tiles):
    ax.imshow(np.clip(img, 0, 1), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(lm.GRAY if ok else lm.CORAL); s.set_linewidth(0.8 if ok else 1.6)
    ax.set_title(name, fontsize=7.5, color=lm.INK if ok else lm.CORAL, pad=3)
    ax.text(0.5, -0.16, "label: 7" if ok else "not a 7!", transform=ax.transAxes, ha="center",
            va="top", fontsize=7, color=lm.GRAY if ok else lm.CORAL)
fig.subplots_adjust(wspace=0.12, left=0.01, right=0.99, top=0.82, bottom=0.2)
lm.save(fig, __file__, "ch07_augment")
