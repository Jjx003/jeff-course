"""Chapter 5, Section 5: momentum. Paths on a narrow valley, the flattened rate curve,
steps needed against condition number, and the shrinking-ellipse picture."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import (lm, C_GD, C_HB, C_NAG, gd, heavy_ball, nesterov, terrain, path,
                         star, start, frame)


def rot(deg):
    a = np.radians(deg); return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# ---------------- paths on a kappa = 50 valley ----------------
kap = 50
Q = rot(-30)
lams = np.array([1.0, 1.0/kap])
H = Q @ np.diag(lams) @ Q.T
grad = lambda t: H @ t
x0 = Q @ np.array([-0.9, -1.9])
K = 40
sk = np.sqrt(kap)
ETA, BETA = 1.0, 0.75          # the same settings for all three methods
runs = [("(a) gradient descent", C_GD, gd(grad, x0, ETA, K)),
        ("(b) heavy ball", C_HB, heavy_ball(grad, x0, ETA, BETA, K)),
        ("(c) Nesterov", C_NAG, nesterov(grad, x0, ETA, BETA, K))]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
f0 = 0.5*x0 @ H @ x0
s = np.linspace(-2.2, 2.2, 300); X, Y = np.meshgrid(s, s)
F = 0.5*(H[0, 0]*X**2 + 2*H[0, 1]*X*Y + H[1, 1]*Y**2)
for i, (title, col, P) in enumerate(runs):
    ax = fig.add_axes([i*0.205, 0.08, 0.19, 0.80])
    terrain(ax, X, Y, F, f0*np.array([0.02, 0.08, 0.2, 0.4, 0.7, 1.0, 1.5]),
            fill_levels=np.linspace(0, 14*f0, 50), alpha=0.7)
    path(ax, P, col, lw=0.8, ms=1.9, mew=0)
    start(ax, x0); star(ax, (0, 0), s=45)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); frame(ax)
    fig.text(i*0.205, 0.99, title, fontsize=8.5, va="top")
    ax.text(0.5, -0.03, f"{K} steps", transform=ax.transAxes, ha="center", va="top",
            fontsize=7.5, color=lm.GRAY)
ax = fig.add_axes([0.70, 0.17, 0.29, 0.71])
KK = 150
long = [("GD", C_GD, gd(grad, x0, ETA, KK)),
        ("heavy ball", C_HB, heavy_ball(grad, x0, ETA, BETA, KK)),
        ("Nesterov", C_NAG, nesterov(grad, x0, ETA, BETA, KK))]
for name, col, P in long:
    fk = np.einsum("ki,ij,kj->k", P, H, P)*0.5/f0
    ks = np.arange(len(fk)); keep = fk > 1e-15
    ax.semilogy(ks[keep], fk[keep], color=col, lw=1.3)
ax.set_xlim(0, KK); ax.set_ylim(1e-12, 5)
ax.set_yticks([1e-12, 1e-8, 1e-4, 1])
ax.set_xlabel("step $k$", labelpad=1)
ax.set_ylabel(r"relative loss gap", labelpad=1)
ax.text(100, 2e-2, "GD", color=C_GD, fontsize=8)
ax.text(25, 1e-11, "heavy ball", color=C_HB, fontsize=8, ha="center")
ax.text(105, 1e-7, "Nesterov", color=C_NAG, fontsize=8)
fig.text(0.635, 0.99, "(d) loss against step", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_momentum_paths")

# ---------------- the rate curve, flattened; and steps against kappa ----------------
def hb_rate(el, beta):
    r = np.roots([1, -(1 + beta - el), beta]); return np.max(np.abs(r))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.25))
ax = fig.add_axes([0.08, 0.17, 0.39, 0.70])
el = np.linspace(0.0, 3.3, 700)
ax.plot(el, np.abs(1 - el), color=C_GD, lw=1.3)
beta = 0.5
rb = np.array([hb_rate(e, beta) for e in el])
lo, hi = (1 - np.sqrt(beta))**2, (1 + np.sqrt(beta))**2
ax.axvspan(lo, hi, color=C_HB, alpha=0.07, lw=0)
ax.plot(el, rb, color=C_HB, lw=1.8)
ax.axhline(1, color="#AAAAAA", lw=0.6, ls=(0, (3, 3)))
ax.set_xlim(0, 3.3); ax.set_ylim(0, 1.3)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel(r"$\eta\lambda$", labelpad=1)
ax.set_ylabel("shrink factor per step", labelpad=1)
ax.text(1.0, 0.84, r"flat at $\sqrt{\beta}\approx 0.71$", color=C_HB, fontsize=7.5, ha="center")
ax.text(1.78, 0.42, "GD", color=C_GD, fontsize=7.5)
ax.text(2.35, 0.2, "momentum\nband", color=C_HB, fontsize=7, ha="center", alpha=0.9)
fig.text(0.0, 0.99, r"(a) heavy ball, $\beta = 0.5$", fontsize=8.5, va="top")

ax = fig.add_axes([0.61, 0.17, 0.38, 0.70])
kk = np.logspace(0.05, 4, 200)
gd_steps = np.log(1e6)/-np.log((kk - 1)/(kk + 1))
hb_steps = np.log(1e6)/-np.log((np.sqrt(kk) - 1)/(np.sqrt(kk) + 1))
ax.loglog(kk, gd_steps, color=C_GD, lw=1.6)
ax.loglog(kk, hb_steps, color=C_HB, lw=1.6)
for k0 in [14.13, 100]:
    a = np.log(1e6)/-np.log((k0 - 1)/(k0 + 1)); b = np.log(1e6)/-np.log((np.sqrt(k0) - 1)/(np.sqrt(k0) + 1))
    ax.plot([k0, k0], [b, a], color="#BBBBBB", lw=0.6, zorder=0)
    ax.plot([k0], [a], "o", ms=3, color=C_GD); ax.plot([k0], [b], "o", ms=3, color=C_HB)
    ax.text(k0*1.25, a, f"{np.ceil(a):.0f}", fontsize=7, color=C_GD, va="top")
    ax.text(k0*1.25, b, f"{np.ceil(b):.0f}", fontsize=7, color=C_HB, va="top")
ax.set_xlim(1.1, 1e4); ax.set_ylim(1, 3e4)
ax.set_xlabel(r"condition number $\kappa$", labelpad=1)
ax.set_ylabel(r"steps to shrink error $10^6\times$", labelpad=1, fontsize=8)
ax.text(30, 4e3, r"GD $\propto \kappa$", color=C_GD, fontsize=7.5, rotation=0)
ax.text(2000, 11, r"momentum $\propto \sqrt{\kappa}$", color=C_HB, fontsize=7.5, ha="center")
fig.text(0.54, 0.99, "(b) the price of a narrow valley", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_momentum_rate")

# ---------------- margin: the shrinking ellipses ----------------
fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.55))
beta = 0.8; el = 0.6; sv = 1 + beta - el
e = [1.0, 1.0]
for _ in range(40):
    e.append(sv*e[-1] - beta*e[-2])
e = np.array(e)
pts = np.array([e[1:], e[:-1]]).T          # (e_k, e_{k-1})
u = np.linspace(-1.6, 1.6, 300); A, Bm = np.meshgrid(u, u)
Qf = A**2 - sv*A*Bm + beta*Bm**2
q0 = pts[0, 0]**2 - sv*pts[0, 0]*pts[0, 1] + beta*pts[0, 1]**2
ax.contour(A, Bm, Qf, levels=sorted(q0*beta**np.arange(0, 12, 2)), colors=C_HB, linewidths=0.5, alpha=0.6)
ax.plot(pts[:25, 0], pts[:25, 1], "-", color=lm.INK, lw=0.5, alpha=0.6)
ax.plot(pts[:25, 0], pts[:25, 1], "o", color=C_HB, ms=2.0, mew=0)
ax.plot([pts[0, 0]], [pts[0, 1]], "o", ms=3.5, mfc="white", mec=lm.INK, mew=0.8)
ax.set_aspect("equal"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("$e_k$", labelpad=1); ax.set_ylabel("$e_{k-1}$", labelpad=1)
frame(ax)
lm.save(fig, __file__, "ch05_ellipses")
