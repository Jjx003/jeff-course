"""Chapter 4: an autoregressive model of (synthetic) binary digits.

Trains a MADE (ch04_common) on 12,000 synthetic 14x14 binarised digits
rendered from fonts (no real dataset), and an independent-pixel baseline.
Produces two figures:
  ch04_ar_samples  training images | independent-pixel samples | MADE samples
  ch04_ar_steps    three MADE samples drawn pixel by pixel in raster order
Held-out negative log-likelihoods (nats per image) are printed for the text.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch04_common import S, INKMAP, make_digits, MADE, tile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="C2185B")
D = S * S
X, _ = make_digits(14000, seed=0)
Xtr, Xte = X[:12000], X[12000:]

md = MADE(D, H=600, seed=0).fit(Xtr, epochs=40, batch=100, lr=1e-3)
p = Xtr.mean(0).clip(1e-3, 1 - 1e-3)
nll_ind = -(Xte * np.log(p) + (1 - Xte) * np.log(1 - p)).sum(1).mean()
nll_ar = md.nll(Xte).mean()
print(f"held-out NLL: independent {nll_ind:.1f} nats, MADE {nll_ar:.1f} nats")
print(f"  bits/pixel: {nll_ind / D / np.log(2):.3f}, {nll_ar / D / np.log(2):.3f}")

rng = np.random.default_rng(7)
ind = (rng.random((24, D)) < p).astype(float)
stages = [0, 42, 84, 126, 168]
smp, snaps = md.sample(24, seed=1, snapshots=stages)

# ---------------------------------------------------------- figure 1
cm = INKMAP.copy(); cm.set_bad("#E4DEE2")
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95),
                        gridspec_kw=dict(wspace=0.08))
titles = ["(a) data (synthetic digits)", "(b) independent pixels",
          "(c) autoregressive (MADE)"]
for ax, imgs, t in zip(axs, [Xte[:24], ind, smp], titles):
    ax.imshow(tile(imgs, 4, 6, pad=2), cmap=cm, vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(t, fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch04_ar_samples")

# ---------------------------------------------------------- figure 2
# value 0 = white, 1 = ink, 0.5 = not yet generated (pale grey)
pend = ListedColormap(["#FFFFFF", "#ECE6EA", "#1E1420"])
rows = [0, 3, 5]
cols = stages + [D]
fig, axs = plt.subplots(len(rows), len(cols), figsize=(lm.WIDTHS["text"], 2.45),
                        gridspec_kw=dict(wspace=0.08, hspace=0.1))
for i, r in enumerate(rows):
    for j, k in enumerate(cols):
        ax = axs[i, j]
        img = snaps[k][r].copy()
        img[k:] = 0.5
        ax.imshow(np.digitize(img.reshape(S, S), [0.25, 0.75]), cmap=pend,
                  vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#C8C8C8"); s.set_linewidth(0.5)
        if k < D:
            yy, xx = divmod(k, S)
            ax.add_patch(Rectangle((xx - 0.5, yy - 0.5), 1, 1, fill=False,
                                   ec=lm.ACCENT, lw=1.3))
        if i == 0:
            ax.set_title(f"{k} of {D}" if k < D else "done", fontsize=8, pad=3)
lm.save(fig, __file__, "ch04_ar_steps")
