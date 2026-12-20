"""Chapter 1: a latent variable model as an infinite mixture (Figure ch01_latent).

Latent z ~ N(0, 1) (one dimension).  A fixed smooth "decoder" maps it into
the plane:  g(z) = r(z) (cos phi(z), sin phi(z)),  phi = 0.6 + 1.05 z,
r = 1.3 + 0.3 z.  Observed x = g(z) + sigma * eps, eps ~ N(0, I_2).
(a) the prior over z, with 300 samples coloured by z;
(b) sigma = 0: the samples g(z) lie exactly on a curve;
(c) sigma = 0.12: a few of the Gaussian blobs N(g(z), sigma^2 I) and the
    marginal density p(x) = int N(x | g(z), sigma^2 I) N(z | 0, 1) dz,
    computed by quadrature over 2,001 values of z;
(d) the same marginal for sigma = 0.35.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import lmstyle as lm

lm.setup(accent="C2185B")
ZMAP = LinearSegmentedColormap.from_list("z", [lm.BLUE, lm.PURPLE, lm.ACCENT])


def g(z):
    phi = 0.6 + 1.05 * z; r = 1.3 + 0.3 * z
    return np.stack([r * np.cos(phi), r * np.sin(phi)], -1)


def marginal(G, sigma):
    zq = np.linspace(-5, 5, 2001); w = np.exp(-zq ** 2 / 2) / np.sqrt(2 * np.pi) * (zq[1] - zq[0])
    C = g(zq)
    d2 = ((G[:, None, :] - C[None]) ** 2).sum(-1)
    return (np.exp(-d2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2) * w).sum(1)


rng = np.random.default_rng(2)
z = rng.standard_normal(300)
xs = np.linspace(-2.6, 2.6, 260); ys = np.linspace(-2.0, 2.4, 220)
G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
print("check integral sigma=.35:", marginal(G, 0.35).sum() * (xs[1] - xs[0]) * (ys[1] - ys[0]))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.95))
gs = fig.add_gridspec(1, 4, width_ratios=[0.8, 1, 1, 1], wspace=0.1)
ax = fig.add_subplot(gs[0]); ax.set_box_aspect((4.4 / 5.2) / 0.8)
zz = np.linspace(-3.2, 3.2, 400)
ax.plot(np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi), zz, color=lm.INK, lw=1.1)
ax.scatter(rng.uniform(0.0, 0.05, len(z)) - 0.06, z, c=z, cmap=ZMAP, vmin=-2.5, vmax=2.5, s=3, lw=0)
ax.set_ylim(-3.2, 3.2); ax.set_xlim(-0.1, 0.48)
ax.set_xticks([]); ax.set_ylabel("latent $z$", labelpad=1)
ax.spines["bottom"].set_visible(False)
ax.text(0.2, 1.4, "$p(z)$", fontsize=8.5)
ax.set_title("(a) prior", fontsize=8.5, loc="left", pad=3)


def frame(ax, title):
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.0, 2.4); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=8.5, loc="left", pad=3)


ax = fig.add_subplot(gs[1]); frame(ax, "(b) $\\sigma = 0$: a curve")
C = g(np.linspace(-3.0, 3.0, 400))
ax.plot(C[:, 0], C[:, 1], color="#bbbbbb", lw=0.8, zorder=1)
X = g(z)
ax.scatter(X[:, 0], X[:, 1], c=z, cmap=ZMAP, vmin=-2.5, vmax=2.5, s=4, lw=0, zorder=2)
lm.annotate(ax, "$\\mathbf{g}(z)$", tuple(g(np.array(0.0)) + np.array([0.05, 0.05])), (1.6, 1.6), color=lm.INK)

for k, (sig, title) in enumerate([(0.12, "(c) $\\sigma = 0.12$"), (0.35, "(d) $\\sigma = 0.35$")]):
    ax = fig.add_subplot(gs[2 + k]); frame(ax, title)
    P = marginal(G, sig).reshape(len(ys), len(xs))
    Ps = np.sqrt(P)
    ax.contourf(xs, ys, Ps, levels=np.linspace(0.05, 1, 12) * Ps.max(), cmap=lm.cmap(), extend="max")
    if k == 0:
        for zi in [-1.6, -0.6, 0.3, 1.2]:
            c = g(np.array(zi))
            ax.add_patch(Circle(c, 2 * sig, fill=False, ec=ZMAP((zi + 2.5) / 5), lw=0.9, zorder=4))
            ax.plot(*c, "o", ms=2.2, color=ZMAP((zi + 2.5) / 5), zorder=5)
lm.save(fig, __file__, "ch01_latent")
