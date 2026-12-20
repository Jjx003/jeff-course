"""Chapter 2: the ELBO for the linear-Gaussian model of Chapter 1 (Figure ch02_elbo).

Model: z ~ N(0, 1), x | z ~ N(w z, s2 I), w = (2, 1), s2 = 0.25, observed
a = (2, 1).  Exact: log p(a) = -2.450, posterior N(20/21, 1/21).
Approximation q(z) = N(m, s^2).  ELBO in closed form:
  E_q log p(a|z) = -(|a - w m|^2 + |w|^2 s^2) / (2 s2) - log(2 pi s2)
  KL(q || p(z))  = (m^2 + s^2 - 1 - log s^2) / 2.
(a) ELBO contours over (m, s), with the path of the reparameterised
    stochastic gradient ascent of the chapter's code listing (seed 0);
(b) the prior, one guess q = N(1, 0.5^2) and the exact posterior;
(c) the ledger log p(a) = ELBO + KL(q || posterior) for three choices of q.
"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
w = np.array([2.0, 1.0]); a = np.array([2.0, 1.0]); s2 = 0.25
C = np.outer(w, w) + s2 * np.eye(2)
logp = -0.5 * a @ np.linalg.solve(C, a) - 0.5 * np.log(np.linalg.det(C)) - np.log(2 * np.pi)
pm, pv = (w @ a / s2) / 21, 1 / 21


def elbo(m, s):
    rec = -((a[0] - w[0] * m) ** 2 + (a[1] - w[1] * m) ** 2 + (w @ w) * s ** 2) / (2 * s2) \
        - np.log(2 * np.pi * s2)
    kl = 0.5 * (m ** 2 + s ** 2 - 1 - np.log(s ** 2))
    return rec - kl


def gap(m, s):
    return 0.5 * (np.log(pv / s ** 2) + (s ** 2 + (m - pm) ** 2) / pv - 1)


print("log p(a) =", logp, " ELBO at posterior =", elbo(pm, np.sqrt(pv)))

# the code listing, recording the path
m, rho = 0.0, 0.0
rng = np.random.default_rng(0)
path = [(m, 1.0)]
for step in range(1, 4001):
    lr = 0.02 / np.sqrt(step)
    s = np.exp(rho); eps = rng.standard_normal(); z = m + s * eps
    d = w @ (a - w * z) / s2
    m, rho = m + lr * (d - m), rho + lr * (d * s * eps - (s ** 2 - 1))
    path.append((m, np.exp(rho)))
path = np.array(path)
print("final", path[-1])

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 0.95], wspace=0.42)

# (a) contours
ax = fig.add_subplot(gs[0])
M, Sg = np.meshgrid(np.linspace(-0.2, 1.6, 300), np.linspace(0.05, 1.15, 300))
E = elbo(M, Sg)
levels = logp - np.array([40, 20, 10, 5, 2.5, 1.2, 0.5, 0.15])
ax.contourf(M, Sg, E, levels=list(levels) + [logp + 0.01], cmap=lm.cmap(), alpha=0.55)
ax.contour(M, Sg, E, levels=levels, colors=lm.ACCENT, linewidths=0.35, alpha=0.6)
ax.plot(path[:, 0], path[:, 1], color=lm.BLUE, lw=0.6, alpha=0.9)
idx = [0, 1, 3, 10, 30, 100]
ax.plot(path[idx, 0], path[idx, 1], "o", ms=2.2, color=lm.BLUE)
ax.plot(pm, np.sqrt(pv), marker="*", ms=9, color=lm.GOLD, mec=lm.INK, mew=0.5, zorder=5)
ax.plot(1.0, 0.5, "s", ms=3.5, color=lm.CORAL, mec="white", mew=0.4, zorder=5)
ax.text(-0.13, 1.07, "start: $q = p(z)$", fontsize=7.5, color=lm.BLUE)
lm.annotate(ax, "exact\nposterior", (pm + 0.05, np.sqrt(pv) - 0.02), (1.2, 0.1), color=lm.INK)
ax.text(1.08, 0.5, "guess", fontsize=7.5, color=lm.CORAL, va="center")
ax.set_xlabel("mean $m$ of $q$"); ax.set_ylabel("std. dev. $s$ of $q$")
ax.set_xlim(-0.2, 1.6); ax.set_ylim(0.05, 1.15)
ax.set_title("(a) ELBO$(m, s)$ and SGD path", fontsize=8.5, loc="left", pad=3)

# (b) densities
ax = fig.add_subplot(gs[1])
zz = np.linspace(-2.5, 2.5, 600)
N = lambda z, mu, v: np.exp(-(z - mu) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
ax.fill_between(zz, N(zz, pm, pv), color=lm.GOLD, alpha=0.25, lw=0)
ax.plot(zz, N(zz, pm, pv), color=lm.GOLD, lw=1.4)
ax.plot(zz, N(zz, 0, 1), color=lm.BLUE, lw=1.2)
ax.plot(zz, N(zz, 1.0, 0.25), color=lm.CORAL, lw=1.2)
ax.text(1.25, 1.55, "posterior\n$p(z\\,|\\,\\mathbf{a})$", fontsize=7.5, color=lm.WARN, linespacing=1.0)
ax.text(-2.4, 0.5, "prior $p(z)$", fontsize=7.5, color=lm.BLUE)
ax.text(1.55, 0.62, "guess $q$", fontsize=7.5, color=lm.CORAL)
ax.set_xlabel("latent $z$"); ax.set_yticks([]); ax.set_ylim(0, 2.0)
ax.spines["left"].set_visible(False)
ax.set_title("(b) three candidate $q$'s", fontsize=8.5, loc="left", pad=3)

# (c) ledger: bars rise from a floor to the ELBO; hatched gap up to log p(a)
ax = fig.add_subplot(gs[2])
FLOOR = -23
cands = [("prior", 0.0, 1.0, lm.BLUE), ("guess", 1.0, 0.5, lm.CORAL),
         ("posterior", pm, np.sqrt(pv), lm.GOLD)]
for i, (lab, m_, s_, col) in enumerate(cands):
    e = elbo(m_, s_); g = gap(m_, s_)
    ax.bar(i, e - FLOOR, bottom=FLOOR, width=0.62, color=col, alpha=0.85, lw=0)
    if g > 0.05:
        ax.bar(i, g, bottom=e, width=0.62, color="white", ec=col, hatch="////", lw=0.6)
    ax.text(i, e - 0.6, f"{e:.2f}", ha="center", va="top", fontsize=7.5,
            color="white" if i == 0 else lm.INK)
ax.axhline(logp, color=lm.INK, lw=0.8, ls=(0, (3, 2)))
ax.text(-0.3, logp + 0.5, "$\\log p(\\mathbf{a}) = -2.45$", fontsize=7.5, ha="left", va="bottom")
ax.text(0, -11.5, "gap\n$=$ KL$(q\\,\\Vert$\nposterior)", fontsize=7, ha="center", va="center",
        linespacing=1.1, bbox=dict(fc="white", ec="none", pad=1.2))
ax.set_xticks(range(3)); ax.set_xticklabels([c[0] for c in cands], fontsize=7.5)
ax.set_ylim(FLOOR, 2.2); ax.set_ylabel("nats")
ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
ax.set_title("(c) ELBO + gap $= \\log p(\\mathbf{a})$", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch02_elbo")
