"""Chapter 1: the three jobs of a generative model (Figure ch01_threejobs).

Synthetic 2-D data (two interleaving half-moons, 600 points, seeded).
A Gaussian mixture with 14 full-covariance components is fitted by EM
(k-means++ start).  (a) the training data; (b) the fitted density, with
log p at two query points; (c) 600 fresh samples drawn from the fitted model.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="C2185B")


def moons(n, rng, noise=0.09):
    t = rng.uniform(0, np.pi, n)
    half = rng.random(n) < 0.5
    x = np.where(half, np.cos(t), 1 - np.cos(t))
    y = np.where(half, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x, y] + rng.normal(0, noise, (n, 2))


def logN(X, mu, S):
    d = X - mu
    L = np.linalg.cholesky(S)
    sol = np.linalg.solve(L, d.T)
    return -0.5 * (sol ** 2).sum(0) - np.log(np.diag(L)).sum() - np.log(2 * np.pi)


def fit_gmm(X, K, rng, iters=300):
    # k-means++ style init
    C = [X[rng.integers(len(X))]]
    for _ in range(K - 1):
        d2 = np.min([((X - c) ** 2).sum(1) for c in C], axis=0)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    mu = np.array(C)
    S = np.array([np.eye(2) * 0.05] * K)
    pi = np.ones(K) / K
    for _ in range(iters):
        lp = np.stack([np.log(pi[k]) + logN(X, mu[k], S[k]) for k in range(K)], 1)
        m = lp.max(1, keepdims=True)
        r = np.exp(lp - m); r /= r.sum(1, keepdims=True)
        Nk = r.sum(0)
        pi = Nk / len(X)
        mu = (r.T @ X) / Nk[:, None]
        for k in range(K):
            d = X - mu[k]
            S[k] = (r[:, k, None] * d).T @ d / Nk[k] + 1e-4 * np.eye(2)
    return pi, mu, S


def logp(X, pi, mu, S):
    lp = np.stack([np.log(pi[k]) + logN(X, mu[k], S[k]) for k in range(len(pi))], 1)
    m = lp.max(1)
    return m + np.log(np.exp(lp - m[:, None]).sum(1))


def sample(n, pi, mu, S, rng):
    ks = rng.choice(len(pi), n, p=pi)
    return np.array([rng.multivariate_normal(mu[k], S[k]) for k in ks])


rng = np.random.default_rng(3)
X = moons(600, rng)
pi, mu, S = fit_gmm(X, 14, rng)
Xnew = sample(600, pi, mu, S, np.random.default_rng(11))
print("train avg log p:", logp(X, pi, mu, S).mean())

xs = np.linspace(-1.5, 2.5, 300); ys = np.linspace(-1.0, 1.5, 200)
G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
D = np.exp(logp(G, pi, mu, S)).reshape(len(ys), len(xs))
q_on = np.array([[0.0, 1.0]]); q_off = np.array([[0.5, 0.25]])
lon, loff = logp(q_on, pi, mu, S)[0], logp(q_off, pi, mu, S)[0]
print("log p on/off:", lon, loff)

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.9),
                        gridspec_kw=dict(wspace=0.08))
for ax in axs:
    ax.set_xlim(-1.5, 2.5); ax.set_ylim(-1.0, 1.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#cccccc"); s.set_linewidth(0.6)
axs[0].scatter(X[:, 0], X[:, 1], s=3.5, color=lm.INK, lw=0, alpha=0.75)
axs[0].set_title("(a) training data", fontsize=8.5, loc="left", pad=3)
Ds = np.sqrt(D)
lev = np.linspace(0.06, 1, 12) * Ds.max()
axs[1].contourf(xs, ys, Ds, levels=lev, cmap=lm.cmap(), extend="max")
axs[1].contour(xs, ys, Ds, levels=lev[::2], colors=lm.ACCENT, linewidths=0.35, alpha=0.5)
for q, l, txt, off in [(q_on, lon, "on the data", (-1.35, 1.25)), (q_off, loff, "between the moons", (0.35, -0.85))]:
    axs[1].plot(*q[0], "o", ms=4.5, mfc="white", mec=lm.INK, mew=0.9, zorder=5)
lm.annotate(axs[1], f"$\\log p = {lon:.1f}$", tuple(q_on[0]), (-1.42, 1.2), color=lm.INK)
lm.annotate(axs[1], f"$\\log p = {loff:.1f}$", tuple(q_off[0]), (0.85, -0.8), color=lm.INK)
axs[1].set_title("(b) evaluate: the density $p_{\\theta}(\\mathbf{x})$", fontsize=8.5, loc="left", pad=3)
axs[2].scatter(Xnew[:, 0], Xnew[:, 1], s=3.5, color=lm.ACCENT, lw=0, alpha=0.8)
axs[2].set_title("(c) generate: new samples", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch01_threejobs")
