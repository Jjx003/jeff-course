"""Chapter 2: vector quantisation (Figure ch02_vq).

(a) A codebook of K = 8 vectors in a 2-D code space (placed by running
    k-means on 400 synthetic encoder outputs drawn from a mixture of
    Gaussian blobs).  Shading: the Voronoi cell of each code vector, i.e.
    the set of encoder outputs that snap to it.  Grey dots: encoder outputs.
(b) One encoder output z_e snapping to its nearest code vector e_k (the
    numbers of the chapter's worked example: z_e = (1.4, 0.3) and the
    codebook (0,0), (2,0), (0,2), (2,2)), and the straight-through
    estimator: the decoder's gradient, computed at z_q = e_k, is copied
    unchanged to z_e.  The gradient arrow's direction and length are
    illustrative.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch
import lmstyle as lm

lm.setup(accent="C2185B")
rng = np.random.default_rng(4)
ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3
centres = np.stack([2.3 * np.cos(ang), 2.0 * np.sin(ang)], 1) + rng.normal(0, 0.3, (6, 2))
Z = np.concatenate([c + rng.normal(0, 0.6, (67, 2)) for c in centres])[:400]
K = 8
E = Z[rng.choice(len(Z), K, replace=False)].copy()
for it in range(50):                                  # k-means (Lloyd)
    a = ((Z[:, None] - E[None]) ** 2).sum(-1).argmin(1)
    for k in range(K):
        if np.any(a == k):
            E[k] = Z[a == k].mean(0)
a = ((Z[:, None] - E[None]) ** 2).sum(-1).argmin(1)

pal = [lm.ACCENT, lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD, lm.TEAL, lm.GRAY]
light = ListedColormap([tuple(0.82 + 0.18 * np.array(to_rgb(c))) for c in pal])

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3), gridspec_kw=dict(wspace=0.12))
ax = axs[0]
g = np.linspace(-4, 4, 400)
G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
cell = ((G[:, None] - E[None]) ** 2).sum(-1).argmin(1).reshape(400, 400)
ax.imshow(cell, origin="lower", extent=(-4, 4, -4, 4), cmap=light, vmin=-0.5, vmax=K - 0.5,
          interpolation="nearest")
ax.scatter(Z[:, 0], Z[:, 1], s=2.5, color="#6b6b6b", lw=0, alpha=0.8)
for k in range(K):
    ax.plot(*E[k], "D", ms=5, color=pal[k], mec="white", mew=0.7)
ax.text(E[0, 0] - 0.22, E[0, 1] + 0.22, "$\\mathbf{e}_k$", fontsize=8, color=lm.INK, ha="right",
        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=5)
ax.set_title("(a) codebook and its cells", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
E2 = np.array([[0, 0], [2, 0], [0, 2], [2, 2.0]])
g2 = np.linspace(-0.7, 2.7, 300)
G2 = np.stack(np.meshgrid(g2, g2), -1).reshape(-1, 2)
cell2 = ((G2[:, None] - E2[None]) ** 2).sum(-1).argmin(1).reshape(300, 300)
pal2 = [lm.BLUE, lm.ACCENT, lm.GREEN, lm.GOLD]
light2 = ListedColormap([tuple(0.85 + 0.15 * np.array(to_rgb(c))) for c in pal2])
ax.imshow(cell2, origin="lower", extent=(-0.7, 2.7, -0.7, 2.7), cmap=light2, vmin=-0.5, vmax=3.5)
names = ["$\\mathbf{e}_1$", "$\\mathbf{e}_2$", "$\\mathbf{e}_3$", "$\\mathbf{e}_4$"]
for k in range(4):
    ax.plot(*E2[k], "D", ms=6, color=pal2[k], mec="white", mew=0.7, zorder=4)
    off = (0.16, -0.22) if k == 1 else (-0.12, 0.14)
    ax.text(E2[k, 0] + off[0], E2[k, 1] + off[1], names[k], fontsize=8,
            ha="left" if k == 1 else "right", color=lm.INK)
ze = np.array([1.4, 0.3])
ax.plot(*ze, "o", ms=5, color=lm.INK, zorder=5)
ax.text(ze[0] - 0.08, ze[1] + 0.17, "$\\mathbf{z}_e$", fontsize=8.5, ha="right")


def arrow(p, q, col, ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw,
                                 linestyle=ls, shrinkA=3, shrinkB=3, zorder=6))


arrow(ze, E2[1], lm.GRAY, ls=(0, (2, 2)))                       # snapping
ax.text(1.25, -0.4, "snap to nearest", fontsize=7, color=lm.GRAY, ha="center")
grad = np.array([0.15, 0.75])
arrow(E2[1], E2[1] + grad, lm.CORAL)                             # decoder gradient at z_q
arrow(ze, ze + grad, lm.CORAL, ls=(0, (3, 1.5)))                 # copied straight through
ax.text(2.18, 0.82, "decoder\ngradient\nat $\\mathbf{z}_q$", fontsize=7, color=lm.CORAL, linespacing=1.0)
ax.text(0.6, 1.0, "copied to\n$\\mathbf{z}_e$", fontsize=7, color=lm.CORAL, linespacing=1.0)
ax.set_xlim(-0.7, 2.7); ax.set_ylim(-0.7, 2.7)
ax.set_title("(b) snap, and the gradients", fontsize=8.5, loc="left", pad=3)
for ax in axs:
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
lm.save(fig, __file__, "ch02_vq")
