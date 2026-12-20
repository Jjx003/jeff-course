"""Ch 5: offline vs online DPO when the data were collected elsewhere.

Synthetic 1-D response space y (141 grid points). Reference policy
pi_ref(y) ~ N(0, 1). Hidden true reward r*(y): rises with y up to y = 2,
then falls steeply (think 'more detail helps, until it becomes padding').
Policy family: log pi_theta(y) = log pi_ref(y) + theta_1 y + theta_2 y^2 / 4
(minus the normaliser), theta starting at 0.
Preferences come from Bradley--Terry with r*. Both methods use the exact
expected DPO gradient (as if comparisons were unlimited):
  offline: pairs drawn from pi_ref, fixed for the whole run;
  online:  pairs drawn from the current policy pi_theta at every step.
Each is run to convergence for a sweep of beta.
(a) the world and the converged policies at beta = 0.2;
(b) true reward against KL(pi || pi_ref) as beta shrinks, with the ideal
    curve pi*_beta = pi_ref exp(r*/beta)/Z for reference.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
y = np.linspace(-3.5, 7, 141)
lref = -y ** 2 / 2; lref -= np.log(np.exp(lref).sum()); pref = np.exp(lref)
rstar = np.where(y < 2, y, 2 - 1.5 * (y - 2))
Phi = np.stack([y, y ** 2 / 4], 1)
sig = lambda t: 1 / (1 + np.exp(-t))
P = sig(rstar[:, None] - rstar[None, :])
D = Phi[:, None, :] - Phi[None, :, :]


def pol(th):
    l = lref + Phi @ th; l -= l.max(); p = np.exp(l); return p / p.sum()


def expgrad(th, mu, beta):
    p = pol(th); h = np.log(p) - lref
    s = P - sig(beta * (h[:, None] - h[None, :]))
    return np.einsum('ij,ijk->k', mu[:, None] * mu[None, :] * s * beta, D)


def train(beta, online, steps=8000):
    th = np.zeros(2)
    for _ in range(steps):
        g = expgrad(th, pol(th) if online else pref, beta)
        th += g / beta ** 2
    assert np.abs(g).max() < 1e-4, (beta, online, g)
    return pol(th)


kl = lambda p: (p * np.log(p / pref)).sum()
betas = np.geomspace(2.0, 0.08, 12)
res = {"off": [], "on": [], "ideal": []}
for b in betas:
    po, pn = train(b, False), train(b, True)
    ps = pref * np.exp(rstar / b); ps /= ps.sum()
    for k, p in zip(["off", "on", "ideal"], [po, pn, ps]):
        res[k].append((kl(p), p @ rstar))
    print(f"beta={b:.3f} off KL={kl(po):.2f} gold={po@rstar:.2f} | on KL={kl(pn):.2f} "
          f"gold={pn@rstar:.2f} | ideal KL={kl(ps):.2f} gold={ps@rstar:.2f}")

b0 = 0.2
po, pn = train(b0, False), train(b0, True)
ps = pref * np.exp(rstar / b0); ps /= ps.sum()
print("beta 0.2: offline mass beyond y=2:", po[y > 2].sum().round(3),
      "online:", pn[y > 2].sum().round(3), "pi_ref:", pref[y > 2].sum().round(3))

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[0.8, 1.2],
                      wspace=0.3, hspace=0.12)
a0 = fig.add_subplot(gs[0, 0])
a0.plot(y, rstar, color=lm.GREEN)
a0.axvspan(2, 7, color=lm.CORAL, alpha=0.06, lw=0)
a0.text(4.6, 0.9, "rarely sampled by $\\pi_{\\mathrm{ref}}$;\nquality falls here", fontsize=7,
        color=lm.CORAL, ha="center")
a0.text(-3.3, 1.3, r"true reward $r^\star(y)$", color=lm.GREEN, fontsize=7.5, ha="left")
a0.set_xlim(-3.5, 7); a0.set_ylim(-5, 3); a0.set_xticks([]); a0.set_yticks([-4, 0, 2])
a0.set_title(r"(a) the world, and the policies at $\beta = 0.2$", loc="left", fontsize=8.5)
a1 = fig.add_subplot(gs[1, 0], sharex=a0)
dy = y[1] - y[0]
a1.axvspan(2, 7, color=lm.CORAL, alpha=0.06, lw=0)
a1.fill_between(y, 0, pref / dy, color=lm.GRAY, alpha=0.25, lw=0)
a1.plot(y, ps / dy, color="#555555", lw=0.9, ls="--")
a1.plot(y, po / dy, color=lm.CORAL, lw=1.6)
a1.plot(y, pn / dy, color=lm.ACCENT, lw=1.6)
top = max(pn.max(), ps.max()) / dy
a1.text(-1.9, 0.12 * top, r"$\pi_{\mathrm{ref}}$", color="#666666", fontsize=8)
a1.text(3.4, 0.2 * top, "offline", color=lm.CORAL, fontsize=7.5)
a1.text(1.45, 0.7 * top, "online", color=lm.ACCENT, fontsize=7.5, ha="right")
a1.text(2.35, 0.7 * top, r"ideal $\pi^\star$", color="#555555", fontsize=7.2)
a1.set_ylim(0, top * 1.05); a1.set_yticks([])
a1.set_xlabel("response space $y$"); a1.spines["left"].set_visible(False)

b = fig.add_subplot(gs[:, 1])
for k, c, lab in [("ideal", "#555555", "ideal"), ("off", lm.CORAL, "offline DPO"),
                  ("on", lm.ACCENT, "online DPO")]:
    arr = np.array(res[k])
    b.plot(arr[:, 0], arr[:, 1], "-o" if k != "ideal" else "--", color=c, ms=2.6,
           lw=1.5 if k != "ideal" else 1.0)
arr = np.array(res["off"])
b.text(arr[-3, 0] - 0.3, arr[-3, 1] - 0.1, "offline DPO", color=lm.CORAL, fontsize=7.5, ha="right", va="top")
arr = np.array(res["on"])
b.text(arr[-1, 0] + 0.2, arr[-1, 1] - 0.55, "online DPO", color=lm.ACCENT, fontsize=7.5, ha="left", va="top")
arr = np.array(res["ideal"])
b.text(arr[-1, 0] + 0.15, arr[-1, 1], "ideal", color="#555555", fontsize=7.2, ha="left", va="center")
b.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
b.set_xlabel(r"KL$(\pi\,\Vert\,\pi_{\mathrm{ref}})$ (nats)")
b.set_ylabel(r"expected true reward")
b.set_title(r"(b) as $\beta$ shrinks", loc="left", fontsize=8.5)
b.set_ylim(-1.2, 2.25)
lm.save(fig, __file__, "ch05_online")
