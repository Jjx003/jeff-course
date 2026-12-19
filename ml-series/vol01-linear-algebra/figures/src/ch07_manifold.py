"""Chapter 7: where linear methods fail.

Produces
  ch07_manifold.pdf  (a) points along a noisy spiral (a curved, one-dimensional
                     structure in the plane) with its first principal
                     direction; (b) position along the spiral vs. the PCA
                     score; (c) position along the spiral vs. the coordinate
                     found by a simple nonlinear method (Isomap: distances
                     measured by hopping between nearest neighbours, then
                     classical multidimensional scaling), computed here from
                     scratch.
All data are synthetic (seeded NumPy random numbers).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse.csgraph import shortest_path

lm.setup(accent="1A5276")
CM = LinearSegmentedColormap.from_list("t", [lm.PURPLE, lm.BLUE, lm.GREEN, lm.GOLD, lm.CORAL])


def spiral(n=500, seed=4):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1, n))
    ang = 0.6 + 3.2 * np.pi * t
    r = 0.6 + 2.6 * t
    X = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    X += rng.standard_normal(X.shape) * 0.06
    return X, t


def isomap_1d(X, k=8):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    n = len(X)
    G = np.full((n, n), np.inf)
    nn = np.argsort(D, axis=1)[:, 1:k + 1]
    for i in range(n):
        G[i, nn[i]] = D[i, nn[i]]
    G = np.minimum(G, G.T)
    G[np.isinf(G)] = 0          # csgraph: 0 means "no edge"
    Dg = shortest_path(G, directed=False)
    # classical MDS: double-centre the squared distances, take the top eigenvector
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (Dg ** 2) @ J
    w, V = np.linalg.eigh(B)
    return V[:, -1] * np.sqrt(w[-1])


def main():
    X, t = spiral()
    Xc = X - X.mean(0)
    w, V = np.linalg.eigh(Xc.T @ Xc / len(X))
    q1 = V[:, -1]
    z = Xc @ q1
    iso = isomap_1d(X)
    if np.corrcoef(iso, t)[0, 1] < 0:
        iso = -iso
    print("corr(t, PCA) =", np.corrcoef(t, z)[0, 1], " corr(t, isomap) =", np.corrcoef(t, iso)[0, 1])
    print("PCA variance shares:", w[::-1] / w.sum())

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
    a = fig.add_axes([0.0, 0.02, 0.30, 0.84])
    b = fig.add_axes([0.40, 0.2, 0.26, 0.66])
    c = fig.add_axes([0.735, 0.2, 0.26, 0.66])
    m = X.mean(0)
    L = 4.2
    a.plot([m[0] - L * q1[0], m[0] + L * q1[0]], [m[1] - L * q1[1], m[1] + L * q1[1]],
           color=lm.INK, lw=1.0, ls=(0, (4, 2)))
    a.scatter(X[:, 0], X[:, 1], c=t, cmap=CM, s=5, lw=0)
    a.text(m[0] + L * q1[0], m[1] + L * q1[1] + 0.25, "$\\mathbf{q}_1$", fontsize=9, ha="center")
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    fig.text(0.0, 0.94, "(a) a curved 1-D structure", fontsize=8.5)
    for ax, val, ttl in ((b, z, "(b) PCA's single coordinate"),
                         (c, iso, "(c) a nonlinear coordinate (Isomap)")):
        ax.scatter(val, t, c=t, cmap=CM, s=4, lw=0)
        ax.set_ylabel("position along spiral", fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["start", "end"])
        ax.set_xticks([])
        fig.text(ax.get_position().x0 - 0.05, 0.94, ttl, fontsize=8.5)
    b.set_xlabel("score on $\\mathbf{q}_1$")
    c.set_xlabel("Isomap coordinate")
    lm.save(fig, __file__, "ch07_manifold")


if __name__ == "__main__":
    main()
