"""Chapter 2: why VAE reconstructions are blurry (Figure ch02_blur).

A toy dataset: one font-rendered "7" (a synthetic glyph, not real data),
shifted horizontally by u = -4, ..., 4 pixels (nine equally likely 28x28
images).  Suppose the code records the shift with Gaussian noise of standard
deviation s pixels: q(z | x_u) = N(z | u, s^2).  For the code z = 0 the
decoder that minimises the expected squared error (or cross-entropy) outputs
the posterior mean
    g*(0) = sum_u w_u x_u,   w_u proportional to exp(-u^2 / (2 s^2)),
which is computed exactly here for s = 0.1, 1, 2, 4.
Bottom panel: the intensity along the middle row of the image for the same
four decoders.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib, logging
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage
import lmstyle as lm

lm.setup(accent="C2185B")
INK = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#1E1420"])
S = 28

f = Figure(figsize=(1, 1), dpi=4 * S); FigureCanvasAgg(f)
f.patch.set_facecolor("black")
f.text(0.5, 0.5, "7", color="white", fontsize=70, family="DejaVu Sans", weight="bold",
       ha="center", va="center")
f.canvas.draw()
big = np.asarray(f.canvas.buffer_rgba())[:, :, 0].astype(float) / 255
base = big.reshape(S, 4, S, 4).mean(axis=(1, 3))
shifts = np.arange(-4, 5)
imgs = np.array([ndimage.shift(base, (0, u), order=1) for u in shifts])

sigmas = [0.1, 1.0, 2.0, 4.0]
outs = []
for s in sigmas:
    wts = np.exp(-shifts ** 2 / (2 * s ** 2)); wts /= wts.sum()
    outs.append(np.tensordot(wts, imgs, 1))
    print(f"s={s}: weights", np.round(wts, 3))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.45))
# top: the nine training images
w9 = 0.86 / 9
for k in range(9):
    ax = fig.add_axes([0.14 + k * w9, 0.70, w9 * 0.92, 0.22])
    ax.imshow(imgs[k], cmap=INK, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#cccccc"); sp.set_linewidth(0.5)
    ax.set_title(f"$u={shifts[k]:+d}$" if shifts[k] else "$u=0$", fontsize=7, pad=1.5)
fig.text(0.125, 0.81, "the nine\ntraining\nimages", ha="right", va="center", fontsize=7.5, linespacing=1.0)

cols = [lm.INK, lm.BLUE, lm.PURPLE, lm.ACCENT]
for k, (s, o) in enumerate(zip(sigmas, outs)):
    ax = fig.add_axes([0.14 + k * 0.125, 0.30, 0.115, 0.3])
    ax.imshow(o, cmap=INK, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(cols[k]); sp.set_linewidth(1.0)
    ax.axhline(S // 2 + 2, color=cols[k], lw=0.5, ls=(0, (2, 2)), alpha=0.7)
    ax.set_title(f"$s = {s:g}$", fontsize=7.5, pad=1.5, color=cols[k])
fig.text(0.125, 0.45, "best\ndecoder\noutput\nfor $z=0$", ha="right", va="center", fontsize=7.5, linespacing=1.0)

ax = fig.add_axes([0.72, 0.30, 0.27, 0.3])
row = S // 2 + 2
for k, (s, o) in enumerate(zip(sigmas, outs)):
    ax.plot(np.arange(S), o[row], color=cols[k], lw=1.1)
ax.set_xlim(0, S - 1); ax.set_ylim(-0.02, 1.05)
ax.set_xticks([]); ax.set_yticks([0, 1])
ax.set_xlabel("pixels along the dashed row", fontsize=7.5, labelpad=1)
ax.set_ylabel("ink", fontsize=7.5, labelpad=1)
lm.save(fig, __file__, "ch02_blur")
