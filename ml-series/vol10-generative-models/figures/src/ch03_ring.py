"""Chapter 3: a healthy GAN run versus mode collapse on a ring of 8 Gaussians
(Figure ch03_ring).

Both rows train the same small NumPy GAN (ch03_common: 2-32-32-2 generator,
2-32-32-1 discriminator, Adam lr 1e-3, beta1 0.5, batch 128, non-saturating
generator loss) on the same synthetic data: 8 Gaussian blobs (std 0.05) on a
circle of radius 2.
  (a) one generator step per discriminator step;
  (b) ten generator steps per discriminator step (the generator gets ahead
      of its critic), shown at consecutive snapshots 100 iterations apart.
Both rows use the same random seed (6), so the only difference is the
step ratio.  Seed check (done separately, not run here): over seeds 0-7,
the 1:1 run was spread around the ring at iteration 4,000 every time (for
7 of the 8 seeds with every mode holding at least 3% of the samples; seed 1
starved one mode), while the 10:1 run collapsed to a tight clump (sample
std < 0.15) at some point within 3,000 iterations for 5 of the 8 seeds.
Background shading is the discriminator's current output D(x) (grey: says
'fake', white: 0.5, pink: says 'real'); dots are 500
generator samples from a fixed batch of latent codes; crosses are the 8 modes.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm
from ch03_common import MLP, Adam, d_step, g_step, ring, ring_modes, sig

lm.setup(accent="C2185B")
DMAP = LinearSegmentedColormap.from_list("dmap", ["#CDD2D8", "#FFFFFF", "#E79BBE"])


def train(seed, kG, snaps, H=32, N=128):
    rng = np.random.default_rng(seed)
    G = MLP([2, H, H, 2], rng)
    D = MLP([2, H, H, 1], rng)
    oG, oD = Adam(G.params()), Adam(D.params())
    zf = np.random.default_rng(99).standard_normal((500, 2))
    g = np.linspace(-3, 3, 121)
    XX, YY = np.meshgrid(g, g)
    grid = np.c_[XX.ravel(), YY.ravel()]
    out = {}
    for it in range(max(snaps) + 1):
        if it in snaps:
            out[it] = (G.forward(zf), sig(D.forward(grid)).reshape(XX.shape))
        d_step(G, D, oD, ring(N, rng), rng.standard_normal((N, 2)))
        for _ in range(kG):
            g_step(G, D, oG, rng.standard_normal((N, 2)))
    return out, XX, YY


rows = [(6, 1, [0, 500, 1000, 2000, 4000]),
        (6, 10, [2000, 2100, 2200, 2300, 2400])]
fig, axs = plt.subplots(2, 5, figsize=(lm.WIDTHS["wide"], 2.95),
                        gridspec_kw=dict(wspace=0.06, hspace=0.32))
mx, my = ring_modes()
for r, (seed, kG, snaps) in enumerate(rows):
    out, XX, YY = train(seed, kG, snaps)
    for j, it in enumerate(snaps):
        ax = axs[r, j]
        s, dv = out[it]
        ax.contourf(XX, YY, dv, levels=np.linspace(0, 1, 11), cmap=DMAP, alpha=0.9)
        ax.scatter(mx, my, marker="+", s=22, color=lm.INK, lw=0.8, zorder=3)
        ax.scatter(s[:, 0], s[:, 1], s=1.8, color="#1F5F8B", alpha=0.8, lw=0, zorder=4)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
        ax.text(0.04, 0.95, f"step {it}", transform=ax.transAxes, fontsize=7,
                va="top", color=lm.INK)
axs[0, 0].set_title("(a) one generator step per discriminator step: all eight modes found",
                    loc="left", fontsize=8.5, pad=3, x=0)
axs[1, 0].set_title("(b) ten generator steps per discriminator step: the samples huddle and hop",
                    loc="left", fontsize=8.5, pad=3, x=0)
lm.save(fig, __file__, "ch03_ring")
