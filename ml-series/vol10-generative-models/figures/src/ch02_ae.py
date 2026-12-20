"""Chapter 2: what a plain autoencoder's latent space looks like
(Figures ch02_ae_latent and ch02_ae_samples).

Data: 4,000 synthetic 20x20 "digits" (classes 0,1,2,3,4,7) rendered from fonts
with random distortions (see ch02_common.py); 3,500 for training.  No real
dataset is used.

ch02_ae_latent: an autoencoder 400 -> 200 -> 2 -> 200 -> 400 (tanh hidden,
  sigmoid output, cross-entropy reconstruction loss) trained with Adam.
  (a) the 2-D codes of 500 held-out images, coloured by digit;
  (b) the decoder applied to a 10 x 10 grid of codes spanning the box that
      holds the codes.
ch02_ae_samples: the same architecture with a 16-D code.
  rows: training images; decoder applied to z ~ N(0, I); decoder applied to
  z drawn from a Gaussian fitted (mean and covariance) to the training codes.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch02_common as C

lm.setup(accent="C2185B")
CLASSES = (0, 1, 2, 3, 4, 7)
COLS = dict(zip(CLASSES, [lm.ACCENT, lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD]))

X, y = C.make_digits(4000, classes=CLASSES, seed=0)
Xtr, Xte, yte = X[:3500], X[3500:], y[3500:]

# ---------------------------------------------------------------- 2-D code
ae = C.VAE(400, d=2, H=200, seed=0, deterministic=True)
h = ae.fit(Xtr, epochs=70, lr=2e-3, log_every=10)
print("AE-2 train loss by epoch:", np.round(h[:, 1], 1))
Z, _, _ = ae.encode(Xte)
lo, hi = Z.min(0), Z.max(0)
print("code box", lo, hi)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.0))
axA = fig.add_axes([0.0, 0.03, 0.46, 0.88])
axB = fig.add_axes([0.53, 0.03, 0.47, 0.88])
for c in CLASSES:
    k = yte == c
    axA.scatter(Z[k, 0], Z[k, 1], s=5, color=COLS[c], lw=0, alpha=0.85)
    cen = np.median(Z[k], 0)
    axA.text(*cen, str(c), fontsize=11, fontweight="bold", color=COLS[c], ha="center", va="center",
             bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=COLS[c], lw=0.6, alpha=0.9))
n = 10
gx = np.linspace(lo[0], hi[0], n); gy = np.linspace(lo[1], hi[1], n)
GX, GY = np.meshgrid(gx, gy)
axA.plot(GX.ravel(), GY.ravel(), "+", ms=3, color="#999999", mew=0.5, zorder=0)
axA.set_xlabel("code $z_1$"); axA.set_ylabel("code $z_2$")
axA.set_title("(a) codes of held-out images", fontsize=8.5, loc="left", pad=3)
Zg = np.array([[a, b] for b in gy[::-1] for a in gx])
axB.imshow(C.tile(C.VAE.decode(ae, Zg)[0], n, n), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
axB.set_xticks([]); axB.set_yticks([])
for s in axB.spines.values():
    s.set_visible(False)
axB.set_title("(b) decoding the grid of $+$ marks", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch02_ae_latent")

# ---------------------------------------------------------------- 16-D code
ae16 = C.VAE(400, d=16, H=200, seed=0, deterministic=True)
h = ae16.fit(Xtr, epochs=60, lr=2e-3, log_every=10)
print("AE-16 train loss by epoch:", np.round(h[:, 1], 1))
Z16, _, _ = ae16.encode(Xtr)
print("AE-16 code means", Z16.mean(0).round(1), "\n  stds", Z16.std(0).round(1))
rng = np.random.default_rng(7)
ncol = 12
rows = [Xtr[:ncol],
        C.VAE.decode(ae16, rng.standard_normal((ncol, 16)))[0],
        C.VAE.decode(ae16, rng.multivariate_normal(Z16.mean(0), np.cov(Z16.T), ncol))[0]]
labels = ["training images", "decode $\\mathbf{z} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$",
          "decode $\\mathbf{z}$ from a\nGaussian fitted to codes"]
fig = plt.figure(figsize=(lm.WIDTHS["text"], 1.55))
for r in range(3):
    ax = fig.add_axes([0.30, 1 - (r + 1) * 0.33 + 0.015, 0.70, 0.30])
    ax.imshow(C.tile(rows[r], 1, ncol), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.285, 1 - (r + 0.5) * 0.33 + 0.015, labels[r], ha="right", va="center", fontsize=7.5,
             linespacing=1.0)
lm.save(fig, __file__, "ch02_ae_samples")

# ---------------------------------------------------------------- thumbnails for the TikZ diagram
def thumb(img, name):
    f = plt.figure(figsize=(0.7, 0.7))
    a = f.add_axes([0, 0, 1, 1])
    C.show(a, img, edge="#999999")
    lm.save(f, __file__, name)


mu0, _, _ = ae16.encode(Xte[:1])
thumb(Xte[0], "ch02_thumb_in")
thumb(C.VAE.decode(ae16, mu0)[0][0], "ch02_thumb_ae")
