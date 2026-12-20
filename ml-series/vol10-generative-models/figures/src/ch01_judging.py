"""Chapter 1: fidelity, coverage and likelihood can disagree (Figure ch01_judging).

Target: equal mixture of 8 round Gaussians (sd 0.12) on a circle of radius 2.
Three hand-built models, each shown with 400 samples:
  (b) "mode dropper": the correct bumps, but only 3 of the 8;
  (c) "blur": one broad Gaussian with the target's mean and covariance;
  (d) the target itself.
For each model we report: the fraction of samples lying within 3 sd of
some target centre ("on the data"), how many of the 8 bumps receive at
least one of the 400 samples, and the average log-likelihood of 5,000
held-out target points.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")
ang = 2 * np.pi * np.arange(8) / 8
MU = 2 * np.c_[np.cos(ang), np.sin(ang)]; S = 0.12


def gmm_logp(X, mus, s, w=None):
    w = np.ones(len(mus)) / len(mus) if w is None else w
    d2 = ((X[:, None] - mus[None]) ** 2).sum(-1)
    lp = np.log(w)[None] - d2 / (2 * s ** 2) - np.log(2 * np.pi * s ** 2)
    m = lp.max(1)
    return m + np.log(np.exp(lp - m[:, None]).sum(1))


def gmm_sample(n, mus, s, rng):
    return mus[rng.integers(len(mus), size=n)] + s * rng.standard_normal((n, 2))


rng = np.random.default_rng(8)
test = gmm_sample(5000, MU, S, rng)
keep = MU[[0, 1, 2]]
C = np.cov(gmm_sample(200000, MU, S, rng).T)
L = np.linalg.cholesky(C)
models = {
    "drop": (gmm_sample(400, keep, S, rng), gmm_logp(test, keep, S)),
    "blur": (rng.standard_normal((400, 2)) @ L.T,
             -0.5 * (np.linalg.solve(L, test.T) ** 2).sum(0) - np.log(np.diag(L)).sum() - np.log(2 * np.pi)),
    "true": (gmm_sample(400, MU, S, rng), gmm_logp(test, MU, S)),
}
stats = {}
for k, (X, lp) in models.items():
    d = np.sqrt(((X[:, None] - MU[None]) ** 2).sum(-1))
    on = (d.min(1) < 3 * S).mean()
    cov = len(set(d.argmin(1)[d.min(1) < 3 * S]))
    stats[k] = (on, cov, lp.mean())
    print(k, "on-data %.3f" % on, "bumps", cov, "test ll %.2f" % lp.mean())

fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.05), gridspec_kw=dict(wspace=0.07))
titles = ["(a) data", "(b) mode dropper", "(c) blur", "(d) the truth"]
for ax, t in zip(axs, titles):
    ax.set_xlim(-3.1, 3.1); ax.set_ylim(-3.1, 3.1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
    ax.set_title(t, fontsize=8.5, loc="left", pad=3)
axs[0].scatter(test[:400, 0], test[:400, 1], s=2.5, color=lm.INK, lw=0)
axs[0].set_xlabel("400 held-out points\nfrom the target\n", fontsize=7.5, linespacing=1.25, labelpad=3)
for ax, k, col in zip(axs[1:], ["drop", "blur", "true"], [lm.ACCENT, lm.ACCENT, lm.ACCENT]):
    for m in MU:
        ax.add_patch(plt.Circle(m, 3 * S, fill=False, ec="#c0c0c0", lw=0.5, ls="--"))
    X = models[k][0]
    ax.scatter(X[:, 0], X[:, 1], s=2.5, color=col, lw=0)
    on, cov, ll = stats[k]
    ll_txt = f"{ll:.1f}" if ll > -1000 else f"{ll:.0f}"
    ax.set_xlabel(f"samples on the data: {100*on:.1f}%\nbumps hit: {cov} of 8\nheld-out $\\log p$: ${ll_txt}$",
                  fontsize=7.5, linespacing=1.25, labelpad=3)
lm.save(fig, __file__, "ch01_judging")
