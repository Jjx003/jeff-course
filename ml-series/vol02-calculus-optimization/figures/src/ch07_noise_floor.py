"""Noisy gradient descent on a parabola: the mean behaves like GD, the spread settles at a floor proportional to eta."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import lm, ptitle, C_GD, C_SGD, C_MB

lam, sig, x0 = 1.0, 1.0, 4.0
rng = np.random.default_rng(11)

def simulate(etas, R):
    x = np.full(R, x0); out = [x.copy()]
    for eta in etas:
        x = x - eta*(lam*x + sig*rng.standard_normal(R)); out.append(x.copy())
    return np.array(out)

def theory(etas):
    m, v = x0, 0.0; ms, vs = [m], [v]
    for eta in etas:
        m = (1 - eta*lam)*m; v = (1 - eta*lam)**2*v + eta**2*sig**2
        ms.append(m); vs.append(v)
    return np.array(ms), np.array(vs)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
# (a) sample paths, eta = 0.1
K = 80; eta = 0.1
X = simulate([eta]*K, 4000)
m, v = theory([eta]*K)
ks = np.arange(K + 1)
ax = fig.add_axes([0.06, 0.16, 0.39, 0.72])
ax.fill_between(ks, m - 2*np.sqrt(v), m + 2*np.sqrt(v), color=C_SGD, alpha=0.13, lw=0)
for j in range(12):
    ax.plot(ks, X[:, j], color=C_SGD, lw=0.55, alpha=0.6)
ax.plot(ks, m, color=C_GD, lw=1.6)
ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
vinf = eta*sig**2/(lam*(2 - eta*lam))
ax.annotate("", xy=(K+1.5, 2*np.sqrt(vinf)), xytext=(K+1.5, -2*np.sqrt(vinf)),
            arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7), annotation_clip=False)
ax.text(K+4.5, 0, "spread\nlevels\noff", fontsize=7.5, va="center")
lm.annotate(ax, "average over runs:\nexactly gradient descent", (14, m[14]), (24, 3.2), color=C_GD)
ax.text(46, -1.45, "12 noisy runs", color=C_SGD, fontsize=7.5)
ax.set_xlim(0, K); ax.set_ylim(-1.8, 4.3)
ax.set_xlabel("step $k$", labelpad=1); ax.set_ylabel("$x_k$", labelpad=1)
ptitle(fig, 0.0, 0.99, "(a) $\\eta = 0.1$: twelve runs, and the $\\pm 2$ standard-deviation band")

# (b) expected excess loss for several eta, and a shrinking schedule
K = 3000; ks = np.arange(K + 1)
ax = fig.add_axes([0.62, 0.16, 0.37, 0.72])
cols = {0.4: lm.CORAL, 0.1: lm.GOLD, 0.025: lm.GREEN}
for eta, c in cols.items():
    X = simulate([eta]*K, 3000); m, v = theory([eta]*K)
    sim = (lam/2*X**2).mean(1); th = lam/2*(m**2 + v)
    ax.loglog(ks[1:], sim[1:], color=c, lw=1.0, alpha=0.55)
    ax.loglog(ks[1:], th[1:], color=c, lw=0.9, ls=(0, (3, 2)))
    fl = eta*sig**2/(2*(2 - eta*lam))
    ax.text(K*1.12, fl, f"$\\eta={eta}$", color=c, fontsize=7.5, va="center")
etas = [2/(lam*(k + 5)) for k in range(K)]
X = simulate(etas, 3000); m, v = theory(etas)
ax.loglog(ks[1:], (lam/2*X**2).mean(1)[1:], color=C_MB, lw=1.0, alpha=0.6)
ax.loglog(ks[1:], (lam/2*(m**2 + v))[1:], color=C_MB, lw=0.9, ls=(0, (3, 2)))
ax.text(15, 1.2e-3, "$\\eta_k = 2/(k+5)$", color=C_MB, fontsize=7.5)
ax.set_xlim(1, K); ax.set_ylim(1e-4, 10)
ax.set_xlabel("step $k$", labelpad=1)
ax.set_ylabel(r"$\mathbb{E}[f(x_k)] - f^\star$", labelpad=1)
ax.text(1.3, 1.6e-4, "solid: simulation (3000 runs)\ndashed: formula", fontsize=7, color=lm.GRAY)
ptitle(fig, 0.56, 0.99, "(b) expected excess loss")
lm.save(fig, __file__, "ch07_noise_floor")
for eta in cols: print(eta, eta*sig**2/(2*(2-eta*lam)))
print("RM end", (lam/2*(m**2+v))[-1], 2/(3*K))
