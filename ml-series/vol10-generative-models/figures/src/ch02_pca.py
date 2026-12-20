"""Chapter 2: linear vs nonlinear autoencoders in the plane (Figure ch02_pca).

(a) 300 points from a correlated 2-D Gaussian.  A linear autoencoder with a
    one-number code (z = u^T x, x_hat = v z) is trained by gradient descent
    on the mean squared reconstruction error; it ends up projecting onto the
    first principal direction (printed check).  Grey segments join points to
    their reconstructions.
(b) 300 points scattered around a curved arc.  A nonlinear autoencoder
    2 -> 32 -> 1 -> 32 -> 2 (tanh hidden layers, linear code and output),
    trained with Adam, reconstructs onto a curve (accent); the best linear
    (PCA) reconstruction (dashed) has to cut straight across the arc.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch02_common import Adam, init_layer

lm.setup(accent="C2185B")
rng = np.random.default_rng(3)

# ---------------- (a) linear autoencoder = PCA
Xa = rng.multivariate_normal([0, 0], [[3.0, 1.6], [1.6, 1.4]], 300)
Xa -= Xa.mean(0)
u = rng.normal(0, 0.5, 2); v = rng.normal(0, 0.5, 2)
for it in range(3000):
    z = Xa @ u; R = np.outer(z, v) - Xa          # residuals
    gv = 2 * (R * z[:, None]).mean(0)
    gu = 2 * ((R @ v)[:, None] * Xa).mean(0)
    u -= 0.02 * gu; v -= 0.02 * gv
evals, evecs = np.linalg.eigh(np.cov(Xa.T, bias=True))
pc = evecs[:, -1]
dirn = v / np.linalg.norm(v)
print("linear AE direction", dirn, " top PC", pc, " |cos| =", abs(dirn @ pc))
print("AE mse", ((np.outer(Xa @ u, v) - Xa) ** 2).sum(1).mean(), " smallest eigenvalue", evals[0])

# ---------------- (b) nonlinear autoencoder on an arc
t = rng.uniform(-1, 1, 300)
arc = lambda t: np.stack([2.2 * np.sin(1.5 * t), 1.6 * np.cos(1.9 * t) - 0.6], -1)
Xb = arc(t) + rng.normal(0, 0.09, (300, 2))
mb = Xb.mean(0); Xc = Xb - mb
P = init_layer(rng, 2, 32) + init_layer(rng, 32, 1) + init_layer(rng, 1, 32) + init_layer(rng, 32, 2)
opt = Adam(P, lr=3e-3)


def forward(X, P):
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    h1 = np.tanh(X @ W1 + b1); z = h1 @ W2 + b2
    h2 = np.tanh(z @ W3 + b3); out = h2 @ W4 + b4
    return h1, z, h2, out


for it in range(6000):
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    h1, z, h2, out = forward(Xc, P)
    d = 2 * (out - Xc) / len(Xc)
    gW4 = h2.T @ d; gb4 = d.sum(0); dh2 = d @ W4.T * (1 - h2 ** 2)
    gW3 = z.T @ dh2; gb3 = dh2.sum(0); dz = dh2 @ W3.T
    gW2 = h1.T @ dz; gb2 = dz.sum(0); dh1 = dz @ W2.T * (1 - h1 ** 2)
    gW1 = Xc.T @ dh1; gb1 = dh1.sum(0)
    opt.step([gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4])
_, zb, _, Rb = forward(Xc, P)
print("nonlinear AE mse", ((Rb - Xc) ** 2).sum(1).mean())
ev_b, evec_b = np.linalg.eigh(np.cov(Xc.T, bias=True))
pcb = evec_b[:, -1]
print("PCA mse on arc", ev_b[0])
zline = np.linspace(zb.min() - 0.1, zb.max() + 0.1, 300)[:, None]
W3, b3, W4, b4 = P[4:]
curve = np.tanh(zline @ W3 + b3) @ W4 + b4 + mb
Rb = Rb + mb

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3), gridspec_kw=dict(wspace=0.12))
for ax in axs:
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)

ax = axs[0]
Ra = np.outer(Xa @ u, v)
for i in range(0, 300, 3):
    ax.plot([Xa[i, 0], Ra[i, 0]], [Xa[i, 1], Ra[i, 1]], color="#bbbbbb", lw=0.6, zorder=1, clip_on=True)
ax.scatter(Xa[:, 0], Xa[:, 1], s=3, color=lm.BLUE, lw=0, zorder=2, alpha=0.8)
L = 5.0
ax.plot([-L * dirn[0], L * dirn[0]], [-L * dirn[1], L * dirn[1]], color=lm.ACCENT, lw=1.6, zorder=3)
allp = np.vstack([Xa, Ra])                    # show every point and segment
ax.set_xlim(allp[:, 0].min() - 0.3, allp[:, 0].max() + 0.3)
ax.set_ylim(allp[:, 1].min() - 0.3, allp[:, 1].max() + 0.3)
print("panel (a) limits", ax.get_xlim(), ax.get_ylim())
ax.text(2.0, -3.1, "reconstructions\nlie on a line", fontsize=7.5, color=lm.ACCENT, ha="center", linespacing=1.0)
ax.set_title("(a) linear: the PCA line", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
for i in range(0, 300, 3):
    ax.plot([Xb[i, 0], Rb[i, 0]], [Xb[i, 1], Rb[i, 1]], color="#bbbbbb", lw=0.6, zorder=1, clip_on=True)
ax.scatter(Xb[:, 0], Xb[:, 1], s=3, color=lm.BLUE, lw=0, zorder=2, alpha=0.8)
ax.plot(curve[:, 0], curve[:, 1], color=lm.ACCENT, lw=1.6, zorder=3)
L = 3.0
ax.plot(mb[0] + np.array([-L, L]) * pcb[0], mb[1] + np.array([-L, L]) * pcb[1],
        color=lm.GRAY, lw=1.0, ls=(0, (3, 2)), zorder=2)
ax.text(0, -0.05, "linear (PCA)", fontsize=7.5, color=lm.GRAY, ha="center", va="top")
ax.text(0, -2.2, "nonlinear decoder: a curve", fontsize=7.5, color=lm.ACCENT, ha="center")
ax.set_xlim(-3.3, 3.3); ax.set_ylim(-2.4, 1.9)
ax.set_title("(b) nonlinear: a learned curve", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch02_pca")
