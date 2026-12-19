"""Chapter 5, Section 3: gradient descent on a quadratic bowl -- decoupling and the condition number."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import (lm, C_GD, grad_lf, loss_lf, gd, terrain, path, star, start,
                         frame, lf_grid, L_STAR, THETA_STAR, H_LF, TERRAIN)

# ---------------- decoupling on the line fit ----------------
lam, V = np.linalg.eigh(H_LF)            # lam[0] gentle, lam[1] steep
V = V * np.sign(V[0, :])                 # make first components positive
eta = 0.2
T0 = np.array([0.0, 2.8])
P = gd(grad_lf, T0, eta, 40)
E = P - THETA_STAR
Zc = E @ V                               # columns: z_gentle, z_steep
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.4))
ax = fig.add_axes([0.0, 0.15, 0.25, 0.74])
W, B, Z = lf_grid((-0.6, 3.6), (-0.4, 3.6))
levels = L_STAR + np.array([0.05, 0.2, 0.5, 1, 2, 4, 8, 15, 25, 40])
terrain(ax, W, B, Z, levels, fill_levels=np.linspace(0, 50, 50))
path(ax, P, C_GD, lw=0.8, ms=2.0)
start(ax, P[0]); star(ax, THETA_STAR)
for k, (c, name) in enumerate([(lm.BLUE, "gentle"), (lm.CORAL, "steep")]):
    v = V[:, k]
    ax.annotate("", xy=THETA_STAR + 1.15*v, xytext=THETA_STAR,
                arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color=c, lw=1.2), zorder=7)
ax.text(2.2, 0.05, "gentle", color=lm.BLUE, fontsize=7.5)
ax.text(2.75, 1.62, "steep", color=lm.CORAL, fontsize=7.5)
ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.4, 3.6); ax.set_aspect("equal")
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=1)
frame(ax)
fig.text(0.0, 0.99, "(a) the path in $(w, b)$", fontsize=8.5, va="top")
# (b) eigen-coordinates
ax = fig.add_axes([0.33, 0.15, 0.27, 0.74])
zz1 = np.linspace(-2.6, 0.6, 300); zz2 = np.linspace(-1.2, 1.2, 300)
Z1, Z2 = np.meshgrid(zz1, zz2)
ZZ = 0.5*(lam[0]*Z1**2 + lam[1]*Z2**2)
terrain(ax, Z1, Z2, ZZ, levels - L_STAR, fill_levels=np.linspace(0, 16, 50))
ax.plot(Zc[:, 0], Zc[:, 1], "-", color=C_GD, lw=0.8, zorder=5)
ax.plot(Zc[:, 0], Zc[:, 1], "o", color=C_GD, ms=2.0, mew=0.4, mec="white", zorder=6)
start(ax, Zc[0]); star(ax, (0, 0))
ax.axhline(0, color=lm.BLUE, lw=0.7, alpha=0.6, zorder=2)
ax.axvline(0, color=lm.CORAL, lw=0.7, alpha=0.6, zorder=2)
ax.set_xlim(-2.6, 0.6); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal")
ax.set_xlabel(r"gentle coordinate $z_1$", labelpad=1)
ax.set_ylabel(r"steep coordinate $z_2$", labelpad=1)
ax.set_xticks([-2, -1, 0]); ax.set_yticks([-1, 0, 1])
frame(ax)
fig.text(0.31, 0.99, "(b) the same path, eigen-coordinates", fontsize=8.5, va="top")
# (c) each coordinate decays geometrically
ax = fig.add_axes([0.71, 0.15, 0.28, 0.74])
ks = np.arange(len(P))
ax.semilogy(ks, np.abs(Zc[:, 0]), "o-", color=lm.BLUE, ms=2.0, lw=1.0)
ax.semilogy(ks, np.abs(Zc[:, 1]), "o-", color=lm.CORAL, ms=2.0, lw=1.0)
ax.set_xlim(0, 40); ax.set_ylim(1e-7, 5)
ax.set_xlabel("step $k$", labelpad=1); ax.set_ylabel("$|z_i|$", labelpad=1)
ax.text(22, 0.9, r"gentle: $\times\,0.881$ per step", color=lm.BLUE, fontsize=7.5, ha="center")
ax.text(1.5, 3e-6, r"steep: $\times\,(-0.681)$", color=lm.CORAL, fontsize=7.5, ha="left")
fig.text(0.665, 0.99, "(c) two independent countdowns", fontsize=8.5, va="top")
print("factors", 1 - eta*lam)
lm.save(fig, __file__, "ch05_decouple")

# ---------------- condition number gallery ----------------
def rot(deg):
    a = np.radians(deg); return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

kappas = [1, 10, 50]
Q = rot(-30)
x0 = Q @ np.array([-0.9, -1.9])
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
curves = []
for i, kap in enumerate(kappas):
    lams = np.array([1.0, 1.0/kap])          # steep = 1, gentle = 1/kappa
    H = Q @ np.diag(lams) @ Q.T
    et = 2/(lams.sum())
    Pk = gd(lambda t: H @ t, x0, et, 30)
    ax = fig.add_axes([i*0.205, 0.08, 0.19, 0.80])
    s = np.linspace(-2.2, 2.2, 300); X, Y = np.meshgrid(s, s)
    F = 0.5*(H[0, 0]*X**2 + 2*H[0, 1]*X*Y + H[1, 1]*Y**2)
    f0 = 0.5*x0 @ H @ x0
    terrain(ax, X, Y, F, f0*np.array([0.02, 0.08, 0.2, 0.4, 0.7, 1.0, 1.5]),
            fill_levels=np.linspace(0, 14*f0, 50), alpha=0.7)
    path(ax, Pk, C_GD, lw=0.8, ms=2.0)
    start(ax, x0); star(ax, (0, 0), s=45)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); frame(ax)
    rho = (kap - 1)/(kap + 1)
    fig.text(i*0.205, 0.99, f"({'abc'[i]}) $\\kappa = {kap}$", fontsize=8.5, va="top")
    ax.text(0.5, -0.03, f"factor {rho:.3f} per step", transform=ax.transAxes, ha="center",
            va="top", fontsize=7.5, color=lm.GRAY)
    fk = np.array([0.5*p @ H @ p for p in Pk])
    curves.append((kap, fk/f0))
ax = fig.add_axes([0.70, 0.17, 0.29, 0.71])
cols = [lm.GREEN, lm.GOLD, C_GD]
for (kap, c), col in zip(curves, cols):
    ks = np.arange(len(c)); keep = c > 1e-16
    ax.semilogy(ks[keep], c[keep], "o-", ms=1.8, lw=1.1, color=col)
ax.set_xlim(0, 30); ax.set_ylim(1e-6, 2)
ax.set_xlabel("step $k$", labelpad=1)
ax.set_ylabel(r"$(f(\theta_k) - f^\star)/(f(\theta_0) - f^\star)$", labelpad=1, fontsize=8)
ax.text(1.6, 1e-5, "$\\kappa=1$:\ndone in\none step", color=lm.GREEN, fontsize=7.5)
ax.text(13, 2e-4, "$\\kappa=10$", color=lm.WARN, fontsize=7.5)
ax.text(16, 0.012, "$\\kappa=50$", color=C_GD, fontsize=7.5)
fig.text(0.635, 0.99, "(d) loss against step", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_condition")
