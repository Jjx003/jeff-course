"""Chapter 2: a trained variational autoencoder (Figures ch02_vae_latent and
ch02_blobs).

Data: the same 4,000 synthetic 20x20 font-rendered "digits" as ch02_ae.py
(classes 0,1,2,3,4,7; 3,500 for training).  No real dataset is used.
Model: encoder 400 -> 200 -> (mu, log sigma^2) in R^d, decoder d -> 200 -> 400
(tanh hidden, sigmoid output), Bernoulli (cross-entropy) likelihood, prior
N(0, I), one reparameterised sample per image, Adam, beta = 1.

ch02_vae_latent: d = 2.
  (a) encoder means mu(x) of 500 held-out images, with the prior's 1, 2 and
      3 standard-deviation circles;
  (b) the decoder mean g(z) on a 12 x 12 grid of z at prior quantiles
      5%, ..., 95% in each coordinate;
  (c) decoder means for 36 draws z ~ N(0, I) from a VAE with d = 16.
ch02_blobs: d = 2.
  (a) the encoder's distributions q(z|x) (ellipses at one standard deviation)
      for 60 held-out images;
  (b) the aggregate posterior (1/N) sum_n q(z|x_n) over all training images,
      next to the prior N(0, I).
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from scipy.stats import norm
import lmstyle as lm
import ch02_common as C

lm.setup(accent="C2185B")
CLASSES = (0, 1, 2, 3, 4, 7)
COLS = dict(zip(CLASSES, [lm.ACCENT, lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD]))

X, y = C.make_digits(4000, classes=CLASSES, seed=0)
Xtr, ytr, Xte, yte = X[:3500], y[:3500], X[3500:], y[3500:]

vae = C.VAE(400, d=2, H=200, seed=0)
h = vae.fit(Xtr, epochs=80, lr=2e-3, log_every=10, Xval=Xte)
print("VAE-2 [epoch, -ELBO, rec, KL, val rec, val KL]\n", np.round(h, 2))
mu, lv, _ = vae.encode(Xte)
sd = np.exp(0.5 * lv)
print("mean encoder std:", sd.mean(0))

vae16 = C.VAE(400, d=16, H=200, seed=0)
h16 = vae16.fit(Xtr, epochs=60, lr=2e-3, log_every=10, Xval=Xte)
print("VAE-16 [epoch, -ELBO, rec, KL, val rec, val KL]\n", np.round(h16, 2))


def frame(ax, lim=3.3):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("$z_1$", labelpad=1); ax.set_ylabel("$z_2$", labelpad=1)


# ---------------------------------------------------------------- latent figure
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 4.25))
axA = fig.add_axes([0.0, 0.36, 0.43, 0.6])
axB = fig.add_axes([0.50, 0.36, 0.50, 0.6])
axC = fig.add_axes([0.0, 0.0, 1.0, 0.24])
for r in (1, 2, 3):
    axA.add_patch(Circle((0, 0), r, fill=False, ec="#999999", lw=0.6, ls=(0, (3, 2)), zorder=0))
for c in CLASSES:
    k = yte == c
    axA.scatter(mu[k, 0], mu[k, 1], s=5, color=COLS[c], lw=0, alpha=0.85)
    cen = np.median(mu[k], 0)
    axA.text(*cen, str(c), fontsize=11, fontweight="bold", color=COLS[c], ha="center", va="center",
             bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=COLS[c], lw=0.6, alpha=0.9))
frame(axA)
axA.set_title("(a) encoder means $\\boldsymbol{\\mu}_{\\boldsymbol{\\phi}}(\\mathbf{x})$", fontsize=8.5, loc="left", pad=3)
n = 12
q = norm.ppf(np.linspace(0.05, 0.95, n))
Zg = np.array([[a, b] for b in q[::-1] for a in q])
axB.imshow(C.tile(C.VAE.decode(vae, Zg)[0], n, n), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
axB.set_xticks([]); axB.set_yticks([])
for s in axB.spines.values():
    s.set_visible(False)
axB.set_title("(b) decoder on a grid of prior quantiles", fontsize=8.5, loc="left", pad=3)
rng = np.random.default_rng(11)
samp = C.VAE.decode(vae16, rng.standard_normal((36, 16)))[0]
axC.imshow(C.tile(samp, 2, 18, pad=3), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
axC.set_xticks([]); axC.set_yticks([])
for s in axC.spines.values():
    s.set_visible(False)
axC.set_title("(c) new samples: decode $\\mathbf{z} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$, 16-dimensional latent",
              fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch02_vae_latent")

# ---------------------------------------------------------------- blobs figure
fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35), gridspec_kw=dict(wspace=0.3))
ax = axs[0]
ax.add_patch(Circle((0, 0), 1, fill=False, ec="#999999", lw=0.6, ls=(0, (3, 2))))
ax.add_patch(Circle((0, 0), 2, fill=False, ec="#999999", lw=0.6, ls=(0, (3, 2))))
pick = np.random.default_rng(1).choice(len(Xte), 60, replace=False)
for i in pick:
    col = COLS[yte[i]]
    ax.add_patch(Ellipse(mu[i], 2 * sd[i, 0], 2 * sd[i, 1], fc=col, ec=col, alpha=0.28, lw=0.6))
    ax.plot(*mu[i], ".", ms=2, color=col)
frame(ax, 3.0)
ax.set_title("(a) $q_{\\boldsymbol{\\phi}}(\\mathbf{z}\\,|\\,\\mathbf{x})$ for 60 images", fontsize=8.5, loc="left", pad=3)
ax = axs[1]
mtr, lvtr, _ = vae.encode(Xtr)
stdr = np.exp(0.5 * lvtr)
g = np.linspace(-3.0, 3.0, 181)
G1, G2 = np.meshgrid(g, g)
agg = np.zeros_like(G1)
for m_, s_ in zip(mtr, stdr):
    agg += norm.pdf(G1, m_[0], s_[0]) * norm.pdf(G2, m_[1], s_[1])
agg /= len(mtr)
prior = norm.pdf(G1) * norm.pdf(G2)
ax.contourf(G1, G2, agg, levels=np.linspace(0.008, agg.max(), 10), cmap=lm.cmap(), extend="max")
ax.contour(G1, G2, prior, levels=[norm.pdf(2) * norm.pdf(0), norm.pdf(1) * norm.pdf(0)],
           colors=[lm.INK], linewidths=0.8, linestyles=[(0, (3, 2))])
frame(ax, 3.0)
ax.text(1.55, 1.75, "prior", fontsize=7.5, color=lm.INK)
ax.set_title("(b) their average vs. the prior", fontsize=8.5, loc="left", pad=3)
print("aggregate posterior mass check:", agg.sum() * (g[1] - g[0]) ** 2)
lm.save(fig, __file__, "ch02_blobs")

# ---------------------------------------------------------------- thumbnail for the TikZ diagram
f = plt.figure(figsize=(0.7, 0.7))
a = f.add_axes([0, 0, 1, 1])
m0, _, _ = vae16.encode(Xte[:1])
C.show(a, C.VAE.decode(vae16, m0)[0][0], edge="#999999")
lm.save(f, __file__, "ch02_thumb_vae")
