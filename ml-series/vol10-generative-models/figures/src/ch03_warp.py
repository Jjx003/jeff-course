"""Chapter 3: a trained generator is a learned warp of the latent space
(Figure ch03_warp).

Trains the same small ring GAN as Figure ch03_ring row (a) (one generator
step per discriminator step, 4,000 iterations, ch03_common; seed 2)
and then pushes structured latent points through the generator: (a) 3,000 latent codes z ~ N(0, I_2), coloured by angle, with
circles of radius 0.5, 1, 1.5, 2 and 16 rays; (b) the same codes and curves
after the generator.  Colours are kept, so you can see where each wedge of the
latent disc ends up.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm
from ch03_common import MLP, Adam, d_step, g_step, ring, ring_modes

lm.setup(accent="C2185B")
CYC = LinearSegmentedColormap.from_list(
    "cyc", [lm.ACCENT, lm.GOLD, lm.GREEN, lm.BLUE, lm.PURPLE, lm.ACCENT])

rng = np.random.default_rng(2)
G = MLP([2, 32, 32, 2], rng)
D = MLP([2, 32, 32, 1], rng)
oG, oD = Adam(G.params()), Adam(D.params())
for it in range(4001):
    d_step(G, D, oD, ring(128, rng), rng.standard_normal((128, 2)))
    g_step(G, D, oG, rng.standard_normal((128, 2)))

z = np.random.default_rng(7).standard_normal((3000, 2))
ang = (np.arctan2(z[:, 1], z[:, 0]) % (2 * np.pi)) / (2 * np.pi)
x = G.forward(z)

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25),
                        gridspec_kw=dict(wspace=0.12))
t = np.linspace(0, 2 * np.pi, 400)
curves = [np.c_[r * np.cos(t), r * np.sin(t)] for r in (0.5, 1.0, 1.5, 2.0)]
rays = [np.c_[np.linspace(0, 2.6, 200) * np.cos(a), np.linspace(0, 2.6, 200) * np.sin(a)]
        for a in np.arange(16) * np.pi / 8]
for ax, pts, f in [(axs[0], z, lambda c: c), (axs[1], x, G.forward)]:
    for c in curves:
        p = f(c); ax.plot(p[:, 0], p[:, 1], color=lm.GRAY, lw=0.5, alpha=0.8, zorder=1)
    for c in rays:
        p = f(c); ax.plot(p[:, 0], p[:, 1], color=lm.GRAY, lw=0.4, alpha=0.5, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], c=ang, cmap=CYC, s=1.5, lw=0, alpha=0.85, zorder=2)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
axs[0].set_xlim(-3, 3); axs[0].set_ylim(-3, 3)
axs[1].set_xlim(-2.9, 2.9); axs[1].set_ylim(-2.9, 2.9)
mx, my = ring_modes()
axs[1].scatter(mx, my, marker="+", s=30, color=lm.INK, lw=0.8, zorder=3)
axs[0].set_title("(a) latent space: $\\mathbf{z} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I}_2)$", fontsize=8.5, pad=2)
axs[1].set_title("(b) data space: $\\mathbf{x} = G(\\mathbf{z})$", fontsize=8.5, pad=2)
fig.text(0.505, 0.53, "$G$", fontsize=11, ha="center", va="center", color=lm.INK)
fig.patches.append(plt.matplotlib.patches.FancyArrowPatch(
    (0.475, 0.43), (0.535, 0.43), transform=fig.transFigure, arrowstyle="-|>",
    mutation_scale=9, color=lm.INK, lw=0.9))
lm.save(fig, __file__, "ch03_warp")
