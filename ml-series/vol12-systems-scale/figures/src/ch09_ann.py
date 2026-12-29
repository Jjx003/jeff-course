"""Chapter 9: an inverted-file (IVF) index for approximate nearest neighbours.

(a) 2-D sketch: 4,000 uniform synthetic points clustered by k-means into 20 cells;
a query searches only the nprobe = 3 cells whose centroids are nearest.
(b) Synthetic 64-dimensional data (40,000 vectors from 400 Gaussian blobs,
unit-normalised, noise sd 1.0 per coordinate around blob centres), k-means with 256 cells; recall@10 against exact search
versus the fraction of the database scanned, as nprobe goes 1 ... 64.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(2)


def kmeans(X, k, iters=20, seed=0):
    r = np.random.default_rng(seed)
    C = X[r.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
    return C, d.argmin(1)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7),
                               gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.3))
# (a) sketch
P = rng.uniform(-1, 1, (4000, 2))
C2, a2 = kmeans(P, 20, seed=1)
q = np.array([0.15, 0.1])
order = np.argsort(((C2 - q) ** 2).sum(1))
probe = set(order[:3])
for j in range(20):
    m = a2 == j
    shade = ["#D5D8DC", "#B4B8BE", "#E6E8EB"][j % 3]
    ax1.scatter(P[m, 0], P[m, 1], s=2.2, color=lm.BLUE if j in probe else shade,
                alpha=0.8 if j in probe else 1.0, lw=0)
ax1.scatter(C2[:, 0], C2[:, 1], s=9, marker="x", color=lm.INK, lw=0.7)
ax1.scatter([q[0]], [q[1]], s=60, marker="*", color=lm.CORAL, zorder=5)
ax1.text(q[0] + 0.07, q[1] + 0.07, "query", color=lm.CORAL, fontsize=8, bbox=dict(fc="white", ec="none", pad=0.6))
ax1.set_xticks([]); ax1.set_yticks([])
for sp in ax1.spines.values():
    sp.set_visible(False)
ax1.set_title("(a) search only the 3 nearest cells", loc="left", fontsize=8.5)
ax1.set_aspect("equal")

# (b) recall vs scanned
D, N, NB, K = 64, 40_000, 400, 256
mus = rng.normal(size=(NB, D))
X = mus[rng.integers(NB, size=N)] + 1.0 * rng.normal(size=(N, D))
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = mus[rng.integers(NB, size=200)] + 1.0 * rng.normal(size=(200, D))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
C, a = kmeans(X, K, iters=15, seed=3)
lists = [np.flatnonzero(a == j) for j in range(K)]
sims = Q @ X.T
true = np.argsort(-sims, axis=1)[:, :10]
probes = [1, 2, 4, 8, 16, 32, 64]
rec, frac = [], []
cs = Q @ C.T
for npb in probes:
    r = s = 0
    for i in range(len(Q)):
        cells = np.argsort(-cs[i])[:npb]
        cand = np.concatenate([lists[j] for j in cells])
        s += len(cand)
        top = cand[np.argsort(-sims[i, cand])[:10]]
        r += len(set(top) & set(true[i])) / 10
    rec.append(r / len(Q)); frac.append(s / len(Q) / N)
ax2.plot(np.array(frac) * 100, np.array(rec) * 100, "-o", color=lm.ACCENT, ms=3.5)
for f_, r_, p_ in zip(frac, rec, probes):
    ax2.text(f_ * 100 * 1.12, r_ * 100 - 3.5, f"{p_}", fontsize=7.2, color=lm.INK)
ax2.text(frac[0] * 100, 99, "labels: nprobe", fontsize=7.5, color=lm.GRAY)
ax2.set_xscale("log")
ax2.set_xlabel("% of database scanned")
ax2.set_ylabel("recall@10 (%)")
ax2.set_ylim(60, 103)
ax2.set_title("(b) recall versus work", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_ann")
for p_, f_, r_ in zip(probes, frac, rec):
    print(p_, round(f_ * 100, 2), round(r_ * 100, 1))
