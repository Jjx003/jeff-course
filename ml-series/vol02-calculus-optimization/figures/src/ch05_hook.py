"""Chapter 5 opening: eta = 0.23 converges, eta = 0.24 explodes, on the line-fitting loss."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import (lm, C_GD, grad_lf, loss_lf, gd, terrain, path, star, start,
                         frame, lf_grid, L_STAR, THETA_STAR)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
W, B, Z = lf_grid((-0.6, 3.6), (-0.4, 3.6))
levels = L_STAR + np.array([0.05, 0.2, 0.5, 1, 2, 4, 8, 15, 25, 40, 60])
T0 = [0.0, 2.8]
runs = [(0.23, "(a) $\\eta = 0.23$: settles", lm.BLUE), (0.24, "(b) $\\eta = 0.24$: blows up", C_GD)]
for i, (eta, title, col) in enumerate(runs):
    ax = fig.add_axes([0.0 + i*0.27, 0.15, 0.25, 0.73])
    terrain(ax, W, B, Z, levels, fill_levels=np.linspace(0, 70, 60))
    P = gd(grad_lf, T0, eta, 45)
    ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=0.55, zorder=5)
    ax.plot(P[:, 0], P[:, 1], "o", color=col, ms=1.9, mew=0, zorder=6)
    start(ax, P[0]); star(ax, THETA_STAR)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.4, 3.6); ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("slope $w$", labelpad=1)
    if i == 0:
        ax.set_ylabel("intercept $b$", labelpad=1)
    else:
        ax.set_yticklabels([])
    frame(ax)
    fig.text(0.0 + i*0.27, 0.99, title, fontsize=8.5, va="top")
# (c) loss gap against step, log scale
ax = fig.add_axes([0.64, 0.15, 0.35, 0.73])
K = 300
for eta, _, col in runs:
    P = gd(grad_lf, T0, eta, K)
    gap = loss_lf(P[:, 0], P[:, 1]) - L_STAR
    ks = np.arange(K + 1)
    keep = gap > 3e-15          # stop before floating-point round-off takes over
    ax.semilogy(ks[keep], gap[keep], color=col, lw=1.5)
ax.set_xlim(0, K); ax.set_ylim(1e-17, 1e8)
ax.set_yticks([1e-15, 1e-10, 1e-5, 1, 1e5])
ax.set_xlabel("step $k$", labelpad=1)
ax.set_ylabel(r"$\mathcal{L}(\theta_k) - \mathcal{L}^\star$", labelpad=1)
ax.text(115, 3e4, "$\\eta = 0.24$", color=C_GD, fontsize=8.5, ha="right")
ax.text(95, 1e-10, "$\\eta = 0.23$", color=lm.BLUE, fontsize=8.5, ha="right")
g0 = float(loss_lf(T0[0], T0[1]) - L_STAR)
ax.axhline(g0, color="#BBBBBB", lw=0.6, ls=(0, (3, 3)), zorder=0)
ax.text(150, g0/3, "starting gap", color=lm.GRAY, fontsize=7.5, va="top")
fig.text(0.585, 0.99, "(c) distance from the best loss", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_knife_edge")
