"""Chapter 2: the beta-VAE trade-off (Figure ch02_beta).

Same synthetic font-rendered digits and architecture as ch02_vae.py, 16-D
latent, trained with loss = reconstruction + beta * KL for
beta in {0.1, 0.3, 1, 3, 10} (40 epochs each, same seed).
(a) held-out "rate" (mean KL, nats) against "distortion" (mean
    reconstruction cross-entropy, nats) for each beta;
(b) for beta = 0.1, 1, 10: decoder means for the encoder means of six
    held-out images (reconstructions), and for six draws z ~ N(0, I)
    (samples; the same six draws for every beta).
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
X, y = C.make_digits(4000, classes=CLASSES, seed=0)
Xtr, Xte = X[:3500], X[3500:]

betas = [0.1, 0.3, 1.0, 3.0, 10.0]
SHOW = [0.1, 1.0, 10.0]
res, rows = [], {}
ncol = 6
Zs = np.random.default_rng(3).standard_normal((ncol, 16))
for b in betas:
    m = C.VAE(400, d=16, H=200, seed=0)
    m.fit(Xtr, epochs=40, lr=2e-3, beta=b, log_every=40)
    ev = np.mean([m.evaluate(Xte) for _ in range(5)], axis=0)
    res.append(ev)
    print(f"beta={b}: distortion {ev[0]:.2f}  rate {ev[1]:.2f}  sum {ev.sum():.2f}")
    if b in SHOW:
        mu, _, _ = m.encode(Xte[:ncol])
        rows[b] = (C.VAE.decode(m, mu)[0], C.VAE.decode(m, Zs)[0])
res = np.array(res)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.4))
ax = fig.add_axes([0.065, 0.17, 0.25, 0.73])
ax.plot(res[:, 1], res[:, 0], color=lm.GRAY, lw=0.8, zorder=1)
for b, (dist, rate) in zip(betas, res):
    col = lm.ACCENT if b == 1 else lm.INK
    ax.plot(rate, dist, "o", ms=4, color=col, zorder=2)
    ax.annotate(f"$\\beta={b:g}$", (rate, dist), xytext=(5, 2), textcoords="offset points",
                fontsize=7.5, color=col)
ax.set_xlabel("rate: KL (nats)", labelpad=1)
ax.set_ylabel("distortion (nats)", labelpad=1)
ax.set_xlim(-1, res[:, 1].max() * 1.3)
ax.set_ylim(res[:, 0].min() - 6, res[:, 0].max() + 8)
ax.set_title("(a) rate against distortion", fontsize=8.5, loc="left", pad=3)

x0, wblk = 0.43, 0.28
fig.text(x0 + wblk / 2, 0.93, "reconstructions", ha="center", fontsize=8)
fig.text(x0 + wblk + 0.015 + wblk / 2, 0.93, "samples from the prior", ha="center", fontsize=8)
fig.text(0.355, 0.97, "(b)", fontsize=8.5)
Xshow = Xte[:ncol]
blocks = [("data", Xshow, None)] + [(b, *rows[b]) for b in SHOW]
hrow = 0.19
for r, (b, rec, smp) in enumerate(blocks):
    ytop = 0.88 - (r + 1) * (hrow + 0.025)
    lab = "originals" if b == "data" else f"$\\beta = {b:g}$"
    fig.text(x0 - 0.01, ytop + hrow / 2, lab, ha="right", va="center", fontsize=8,
             color=lm.ACCENT if b == 1.0 else lm.INK)
    ax = fig.add_axes([x0, ytop, wblk, hrow])
    ax.imshow(C.tile(rec, 1, ncol), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    if smp is not None:
        ax = fig.add_axes([x0 + wblk + 0.015, ytop, wblk, hrow])
        ax.imshow(C.tile(smp, 1, ncol), cmap=C.INKMAP, vmin=0, vmax=1, interpolation="nearest")
        ax.axis("off")
lm.save(fig, __file__, "ch02_beta")
