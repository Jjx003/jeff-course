"""SGD on the four-point line fit: fast start, then a dance around the minimum that only a shrinking step stops."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import (lm, grad_n, grad_lf, loss_lf, THETA_STAR, L_STAR, terrain, star, start,
                         frame, lf_grid, ptitle, C_GD, C_SGD, C_MB)

ETA = 0.05
T0 = np.array([0.0, 0.0])

def run_sgd(K, sched, rng):
    t = T0.copy(); out = [t.copy()]
    order = []
    for k in range(K):
        if not order: order = list(rng.permutation(4))
        n = order.pop()
        t = t - sched(k)*grad_n(t, n); out.append(t.copy())
    return np.array(out)

def run_gd(K):
    t = T0.copy(); out = [t.copy()]
    for k in range(K):
        t = t - ETA*grad_lf(t); out.append(t.copy())
    return np.array(out)

const = lambda k: ETA
decay = lambda k: ETA/(1 + k/25)

K = 2000
rng = np.random.default_rng(7)
P_sgd = run_sgd(K, const, rng)
P_dec = run_sgd(K, decay, np.random.default_rng(7))
P_gd = run_gd(K)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.5))
W, B, Z = lf_grid((-0.3, 2.3), (-0.3, 2.0))
levels = L_STAR + np.array([0.05, 0.2, 0.5, 1, 2, 4, 8, 13])
ax = fig.add_axes([0.0, 0.15, 0.32, 0.74])
terrain(ax, W, B, Z, levels, fill_levels=np.linspace(0, 16, 50), alpha=0.75)
n = 60
ax.plot(P_gd[:n, 0], P_gd[:n, 1], "-", color=C_GD, lw=1.0, zorder=5)
ax.plot(P_gd[:n, 0], P_gd[:n, 1], "o", color=C_GD, ms=1.8, mew=0, zorder=5)
ax.plot(P_sgd[:n, 0], P_sgd[:n, 1], "-", color=C_SGD, lw=0.9, zorder=6)
ax.plot(P_sgd[:n, 0], P_sgd[:n, 1], "o", color=C_SGD, ms=1.8, mew=0, zorder=6)
start(ax, T0); star(ax, THETA_STAR)
ax.text(0.95, 0.25, "gradient\ndescent", color=C_GD, fontsize=7.5)
ax.text(0.08, 1.15, "SGD,\none example\nper step", color=C_SGD, fontsize=7.5)
ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.3, 2.0); ax.set_aspect("equal")
ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=1)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2]); frame(ax)
ptitle(fig, 0.0, 0.99, "(a) the first 60 steps")

# (b) zoom: steps 500-2000, constant vs decaying
z = 0.35
ax = fig.add_axes([0.37, 0.15, 0.285, 0.74])
W2, B2, Z2 = lf_grid((THETA_STAR[0]-z, THETA_STAR[0]+z), (THETA_STAR[1]-z, THETA_STAR[1]+z), n=200)
terrain(ax, W2, B2, Z2, L_STAR + np.array([0.005, 0.02, 0.05, 0.1, 0.16]),
        fill_levels=np.linspace(0.04, 0.4, 40), alpha=0.75)
ax.plot(P_sgd[200:, 0], P_sgd[200:, 1], "-", color=C_SGD, lw=0.35, alpha=0.55, zorder=5)
ax.plot(P_dec[200:, 0], P_dec[200:, 1], "-", color=C_MB, lw=1.0, zorder=10)
ax.plot(P_dec[200, 0], P_dec[200, 1], "o", ms=3.2, mfc="white", mec=C_MB, mew=0.9, zorder=11)
ax.text(P_dec[200, 0] + 0.025, P_dec[200, 1] - 0.01, "step 200", color=C_MB, fontsize=7, va="center")
ax.text(P_dec[-1, 0] + 0.03, P_dec[-1, 1] + 0.035, "step 2000", color=C_MB, fontsize=7, va="center",
        bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.4), zorder=12)
star(ax, THETA_STAR, s=55, z=9)
ax.set_xlim(THETA_STAR[0]-z, THETA_STAR[0]+z); ax.set_ylim(THETA_STAR[1]-z, THETA_STAR[1]+z)
ax.set_aspect("equal"); ax.set_xticks([1.4, 1.6, 1.8]); ax.set_yticks([0.9, 1.1, 1.3])
ax.tick_params(axis="y", pad=1.5); ax.set_xlabel("slope $w$", labelpad=1); frame(ax)
ax.text(THETA_STAR[0]-z+0.02, THETA_STAR[1]+z-0.03, "constant $\\eta$", color=C_SGD, fontsize=7.5, va="top")
ax.text(THETA_STAR[0]+z-0.02, THETA_STAR[1]-z+0.03, "shrinking $\\eta_k$", color=C_MB, fontsize=7.5, ha="right")
ptitle(fig, 0.37, 0.99, "(b) zoom: steps 200 to 2000")

# (c) loss against step
ax = fig.add_axes([0.745, 0.15, 0.245, 0.74])
ks = np.arange(K + 1)
runs_c = np.array([loss_lf(*run_sgd(K, const, np.random.default_rng(s)).T) for s in range(100)]) - L_STAR
runs_d = np.array([loss_lf(*run_sgd(K, decay, np.random.default_rng(s)).T) for s in range(100)]) - L_STAR
ax.loglog(ks[1:], (loss_lf(*P_sgd.T) - L_STAR)[1:], color=C_SGD, lw=0.3, alpha=0.3)
ax.loglog(ks[1:], runs_c.mean(0)[1:], color=C_SGD, lw=1.4)
ax.loglog(ks[1:], runs_d.mean(0)[1:], color=C_MB, lw=1.4)
gdl = loss_lf(*P_gd.T) - L_STAR
keep = gdl > 1e-12
ax.loglog(ks[1:][keep[1:]], gdl[1:][keep[1:]], color=C_GD, lw=1.2)
ax.set_xlim(1, K); ax.set_ylim(1e-6, 30)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel("step $k$", labelpad=1)
ax.set_ylabel(r"$\mathcal{L}(\theta_k)-\mathcal{L}^\star$", labelpad=1)
ax.text(25, 0.12, "constant $\\eta$ (one run,\nand average of 100)", color=C_SGD, fontsize=7)
ax.text(2000, 3e-6, "shrinking $\\eta_k$\n(average of 100)", color=C_MB, fontsize=7, ha="right")
ax.text(12, 2e-6, "GD", color=C_GD, fontsize=7.5)
ptitle(fig, 0.685, 0.99, "(c) distance from the best loss")
lm.save(fig, __file__, "ch07_sgd_paths")
print("const floor", runs_c.mean(0)[-500:].mean(), "decay end", runs_d.mean(0)[-1], "gd at 200", gdl[200])
