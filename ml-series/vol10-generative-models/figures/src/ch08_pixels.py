"""Chapter 8: pixel distance is a poor judge of similarity (Figure ch08_pixels).

A synthetic 64x64 greyscale scene (a sun and a brick wall) and three edited
copies: shifted two pixels to the right (wrapping round), Gaussian-blurred
(sigma = 2 px), and with Gaussian noise (sd 0.25, clipped to [0, 1]).
Under each copy: its root-mean-square pixel distance from the original.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import lmstyle as lm

lm.setup(accent="C2185B")


def scene(n=64):
    y, x = np.mgrid[0:n, 0:n]
    img = np.full((n, n), 0.15)
    wall = (y > 30) & (x > 8) & (x < 56)
    bricks = ((y // 4) % 2 == 0) ^ (((x + 2 * ((y // 4) % 2)) // 6) % 2 == 0)
    img[wall] = np.where(bricks[wall], 0.85, 0.35)
    img[(x - 46) ** 2 + (y - 12) ** 2 < 49] = 1.0
    return img


img = scene()
rng = np.random.default_rng(0)
edits = [("original", img),
         ("shifted 2 pixels", np.roll(img, 2, axis=1)),
         ("blurred", gaussian_filter(img, 2.0)),
         ("noisy", np.clip(img + 0.25 * rng.standard_normal(img.shape), 0, 1))]
rms = [np.sqrt(((e - img) ** 2).mean()) for _, e in edits]
for (n, _), r in zip(edits, rms):
    print(f"{n:18s} rms distance {r:.3f}")

fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["text"], 1.62), gridspec_kw=dict(wspace=0.08))
for i, (ax, (name, e), r) in enumerate(zip(axs, edits, rms)):
    ax.imshow(e, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title(name, fontsize=8, pad=3)
    if i == 0:
        ax.set_xlabel("distance 0", fontsize=8, labelpad=3)
    else:
        col = lm.CORAL if i == 1 else lm.INK
        ax.set_xlabel(f"distance {r:.2f}", fontsize=8, labelpad=3, color=col,
                      fontweight="bold" if i == 1 else "normal")
lm.save(fig, __file__, "ch08_pixels")
