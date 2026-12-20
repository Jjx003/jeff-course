"""Chapter 7: how many clusters?  and hierarchical clustering.
ch07_choosek: 300 synthetic points from four Gaussian blobs.
    (a) the data; (b) the k-means objective J for K = 1..9 (best of 10
    k-means++ runs each): always falling, with an elbow at K = 4;
    (c) full-covariance Gaussian mixtures fitted by EM: the training
    log-likelihood keeps rising, while BIC = P ln N - 2 l (P = 6K - 1
    free parameters in two dimensions) is smallest at K = 4.
ch07_dendrogram: average-linkage agglomerative clustering of 14 synthetic
    points; cutting the tree at the dashed height gives three clusters."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import lmstyle as lm
import ch07_lib as L

lm.setup(accent="A93226")
COLS = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD]


def fig_choosek():
    rng = np.random.default_rng(21)
    cent = [(0, 0), (4.5, 0.5), (1.0, 4.0), (5.0, 4.6)]
    sds = [0.7, 0.9, 0.6, 0.8]
    ns = [90, 80, 60, 70]
    X = np.vstack([rng.normal(c, s, (n, 2)) for c, s, n in zip(cent, sds, ns)])
    N = len(X)
    Ks = np.arange(1, 10)
    Js, lls, bics = [], [], []
    for K in Ks:
        bestJ, bestC = np.inf, None
        for _ in range(10):
            C, z, J = L.kmeans(X, L.kmeanspp_init(X, K, rng))
            if J < bestJ:
                bestJ, bestC = J, C
        Js.append(bestJ)
        bestll = -np.inf
        for r in range(12):
            C0 = bestC if r == 0 else L.kmeans(X, L.kmeanspp_init(X, K, rng))[0]
            h = L.em_history(X, C0, np.array([np.cov(X.T) / K] * K), np.ones(K) / K, 300, reg=1e-4)
            bestll = max(bestll, h[-1]["ll"])
        lls.append(bestll)
        P = 6 * K - 1
        bics.append(P * np.log(N) - 2 * bestll)
    Js, lls, bics = map(np.array, (Js, lls, bics))
    print("J:", Js.round(0)); print("ll:", lls.round(1)); print("BIC:", bics.round(1), "argmin K =", Ks[bics.argmin()])
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    ax.scatter(X[:, 0], X[:, 1], s=4, color="#777777", lw=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title("(a) the data", fontsize=8.5, loc="left", pad=3)
    ax = fig.add_subplot(gs[1])
    ax.plot(Ks, Js, color=lm.ACCENT, marker="o", ms=3.5, lw=1.3)
    ax.set_xticks(Ks); ax.set_xlabel("$K$", labelpad=1); ax.set_ylabel("$J$", labelpad=1)
    lm.annotate(ax, "elbow", (4, Js[3]), (5.6, Js[1] * 0.75), color=lm.INK)
    ax.set_title("(b) k-means objective", fontsize=8.5, loc="left", pad=3)
    ax = fig.add_subplot(gs[2])
    ax.plot(Ks, bics, color=lm.ACCENT, marker="o", ms=3.5, lw=1.3)
    ax.plot(Ks, -2 * lls, color=lm.GRAY, marker="o", ms=3, lw=1.1)
    ax.set_xticks(Ks); ax.set_xlabel("$K$", labelpad=1)
    ax.text(8.9, bics[-1] + 25, "BIC", color=lm.ACCENT, fontsize=8, ha="right", va="bottom")
    ax.text(6.0, -2 * lls[5] + 30, "$-2\\,\\ell$ (training)", color="#666666", fontsize=8, ha="left", va="bottom")
    k = bics.argmin()
    ax.plot(Ks[k], bics[k], "o", ms=7, mfc="none", mec=lm.INK, mew=1.0)
    lm.annotate(ax, "smallest\nBIC", (Ks[k] + 0.1, bics[k] + 8), (5.2, bics[k] + 230), color=lm.INK)
    ax.set_title("(c) Gaussian mixture", fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch07_choosek")


def fig_dendrogram():
    rng = np.random.default_rng(21)
    groups = [((0.0, 0.0), 5, 0.6), ((3.4, 0.4), 5, 0.6), ((1.5, 3.2), 4, 0.55)]
    X = np.vstack([rng.normal(c, s, (n, 2)) for c, n, s in groups])
    labels = [chr(ord("A") + i) for i in range(len(X))]
    Z = linkage(X, method="average")
    cut = 0.5 * (Z[-3, 2] + Z[-2, 2])
    cl = fcluster(Z, t=cut, criterion="distance")
    print("merge heights:", Z[:, 2].round(2), "cut at", round(cut, 2), "clusters", cl)
    # map cluster ids to colours by mean x
    ids = sorted(set(cl), key=lambda c: X[cl == c, 0].mean() + 2 * X[cl == c, 1].mean())
    cmap = {c: COLS[i] for i, c in enumerate(ids)}
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.45),
                            gridspec_kw=dict(width_ratios=[1.0, 1.0], wspace=0.22))
    ax = axs[0]
    # place each letter in whichever of 12 directions keeps it farthest from
    # every point and every letter already placed (greedy, crowded points first)
    r_lab = 0.32
    dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    crowd = [np.sort(np.linalg.norm(X - p, axis=1))[1] for p in X]
    placed = []
    for i in np.argsort(crowd):
        p = X[i]
        def clearance(d):
            q = p + r_lab * d
            others = [np.linalg.norm(q - X[j]) for j in range(len(X)) if j != i]
            others += [np.linalg.norm(q - t) * 0.8 for t in placed]
            return min(others)
        d = max(dirs, key=clearance)
        q = p + r_lab * d
        placed.append(q)
        ax.text(*q, labels[i], fontsize=7.5, color=lm.INK, ha="center", va="center", zorder=4)
    for i, p in enumerate(X):
        ax.scatter(*p, s=18, color=cmap[cl[i]], zorder=3, lw=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.margins(0.12)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title("(a) 14 points", fontsize=8.5, loc="left", pad=3)
    ax = axs[1]
    lc = {}
    def link_col(k):
        # colour a link if all its leaves are in one cluster
        n = len(X)
        def leaves(k):
            if k < n:
                return [k]
            a, b = int(Z[k - n, 0]), int(Z[k - n, 1])
            return leaves(a) + leaves(b)
        lv = leaves(k)
        cs = set(cl[lv])
        return cmap[cs.pop()] if len(cs) == 1 else "#888888"
    dendrogram(Z, labels=labels, ax=ax, link_color_func=link_col, leaf_font_size=7.5)
    ax.axhline(cut, color=lm.INK, lw=0.8, ls="--")
    ax.set_xlim(0, 162)
    ax.text(161, cut + 0.08, "cut here:\n3 clusters", fontsize=7.2, ha="right", va="bottom", linespacing=1.0)
    ax.set_ylabel("merge distance", labelpad=1)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("(b) the dendrogram", fontsize=8.5, loc="left", pad=3)
    lm.save(fig, __file__, "ch07_dendrogram")


if __name__ == "__main__":
    fig_choosek()
    fig_dendrogram()
