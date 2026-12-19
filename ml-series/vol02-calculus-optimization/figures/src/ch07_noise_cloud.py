"""Minibatch gradients scatter around the true gradient; the spread shrinks like 1/sqrt(B)."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, frame, ptitle, C_GD, C_MB, C_SGD

rng = np.random.default_rng(3)
N = 1000
x = rng.uniform(0, 3, N)
y = 1.6*x + 1.1 + 0.7*rng.standard_normal(N)
th = np.array([0.6, 0.3])
r = th[0]*x + th[1] - y
G = np.stack([2*r*x, 2*r], 1)           # per-example gradients, N x 2
g = G.mean(0)
sig2 = np.mean(np.sum((G - g)**2, 1))
print("true grad", g, "sigma", np.sqrt(sig2), "|g|", np.linalg.norm(g))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.7))
Bs = [1, 4, 16, 64]
lim_x, lim_y = (-30, 3), (-13, 2.5)
pos = [(0.0, 0.56), (0.29, 0.56), (0.0, 0.15), (0.29, 0.15)]
for B, (px, py) in zip(Bs, pos):
    ax = fig.add_axes([px + 0.045, py, 0.27, 0.34])
    if B == 1:
        pts = G[rng.choice(N, 400, replace=False)]
    else:
        pts = np.array([G[rng.choice(N, B, replace=True)].mean(0) for _ in range(400)])
    ax.scatter(pts[:, 0], pts[:, 1], s=2.2, color=C_MB if B > 1 else C_SGD, alpha=0.45, lw=0)
    ax.axhline(0, color="#DDDDDD", lw=0.5, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.5, zorder=0)
    ax.plot([g[0]], [g[1]], "o", ms=4.5, mfc="white", mec=C_GD, mew=1.3, zorder=5)
    # circle of radius sigma/sqrt(B)
    t = np.linspace(0, 2*np.pi, 200); rad = np.sqrt(sig2/B)
    ax.plot(g[0] + rad*np.cos(t), g[1] + rad*np.sin(t), color=C_GD, lw=0.7, ls=(0, (2, 1.5)))
    ax.set_xlim(*lim_x); ax.set_ylim(*lim_y); ax.set_aspect("equal")
    ax.set_xticks([-30, -20, -10, 0]); ax.set_yticks([-10, -5, 0])
    if px > 0: ax.set_yticklabels([])
    if py > 0.3: ax.set_xticklabels([])
    if px == 0: ax.set_ylabel(r"$\partial/\partial b$", labelpad=0)
    if py < 0.3: ax.set_xlabel(r"$\partial/\partial w$", labelpad=1)
    frame(ax)
    ax.text(-29, 1.2, f"$B={B}$", fontsize=8.5, va="top")
ptitle(fig, 0.0, 0.995, "(a) 400 gradient estimates at one point, for four batch sizes")

# (b) RMS error vs B
ax = fig.add_axes([0.71, 0.15, 0.285, 0.75])
Bgrid = np.unique(np.round(np.logspace(0, 3, 22)).astype(int))
rms_wr, rms_wo = [], []
for B in Bgrid:
    e_wr = [np.sum((G[rng.choice(N, B, replace=True)].mean(0) - g)**2) for _ in range(600)]
    e_wo = [np.sum((G[rng.choice(N, B, replace=False)].mean(0) - g)**2) for _ in range(600)]
    rms_wr.append(np.sqrt(np.mean(e_wr))); rms_wo.append(np.sqrt(np.mean(e_wo)))
Bf = np.logspace(0, 3, 200)
ax.loglog(Bf, np.sqrt(sig2/Bf), color=C_GD, lw=1.0, ls=(0, (4, 2)))
ax.loglog(Bf[Bf < N], np.sqrt(sig2/Bf[Bf < N]*(N - Bf[Bf < N])/(N - 1)), color=lm.GRAY, lw=0.8)
ax.loglog(Bgrid, rms_wr, "o", color=C_MB, ms=3.2, mew=0)
ax.loglog(Bgrid[Bgrid < N], np.array(rms_wo)[Bgrid < N], "s", color=lm.GREEN, ms=2.8, mew=0)
ax.axhline(np.linalg.norm(g), color=lm.GOLD, lw=0.8)
ax.text(1.2, np.linalg.norm(g)*1.15, r"size of true gradient", color=lm.GOLD, fontsize=7.5)
ax.text(60, 1.7, r"$\sigma/\sqrt{B}$", color=C_GD, fontsize=8.5)
ax.text(5, 6.5, "with replacement", color=C_MB, fontsize=7.5)
ax.text(70, 0.17, "without\nreplacement", color=lm.GREEN, fontsize=7.5, ha="right")
lm.annotate(ax, "slope $-1/2$:\n100$\\times$ the batch,\n10$\\times$ less noise", (8, np.sqrt(sig2/8)), (1.3, 0.35), color=lm.INK)
ax.set_xlim(0.8, 1300); ax.set_ylim(0.1, 40)
ax.set_xlabel("batch size $B$", labelpad=1)
ax.set_ylabel("RMS error of the estimate", labelpad=1)
ptitle(fig, 0.64, 0.995, "(b) how far off, on average")
lm.save(fig, __file__, "ch07_noise_cloud")
