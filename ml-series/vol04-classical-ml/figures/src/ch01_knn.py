"""Chapter 1: k-nearest neighbours on a synthetic two-class problem.
Data: each class is an equal mixture of four round Gaussian bumps (fixed
centres, sd 0.5), classes equally likely. Because we generated the data we
also know the Bayes-optimal boundary and its error rate.
Figures: ch01_knn_toy (margin), ch01_knn_boundaries (wide), ch01_knn_error (text)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
import lmstyle as lm

lm.setup(accent="A93226")

M0 = np.array([[-1.2, 1.0], [0.6, 1.7], [1.9, -0.4], [-0.2, -1.5]])   # class 0 (blue)
M1 = np.array([[-1.7, -0.6], [0.3, 0.2], [1.5, 1.2], [1.0, -1.6]])    # class 1 (coral)
S = 0.5
N_TRAIN = 300
CCOL = [lm.BLUE, lm.CORAL]


def sample(n, rng):
    y = rng.integers(0, 2, n)
    comp = rng.integers(0, 4, n)
    mu = np.where(y[:, None] == 0, M0[comp], M1[comp])
    return mu + S * rng.standard_normal((n, 2)), y


def dens(X, M):
    d2 = ((X[:, None, :] - M[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * S * S)).mean(1)


def post1(X):
    a, b = dens(X, M0), dens(X, M1)
    return b / (a + b)


def knn_predict(Xtr, ytr, Xq, k, chunk=4000):
    out = np.empty(len(Xq), int)
    for s in range(0, len(Xq), chunk):
        q = Xq[s:s + chunk]
        d2 = ((q[:, None, :] - Xtr[None]) ** 2).sum(-1)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(Xtr) else np.tile(np.arange(len(Xtr)), (len(q), 1))
        out[s:s + chunk] = (ytr[idx].mean(1) > 0.5).astype(int)
    return out


def data():
    Xtr, ytr = sample(N_TRAIN, np.random.default_rng(1))
    Xte, yte = sample(20000, np.random.default_rng(99))
    return Xtr, ytr, Xte, yte


LIM = (-3.0, 3.2, -3.0, 3.1)


def grid(res=320):
    gx = np.linspace(LIM[0], LIM[1], res); gy = np.linspace(LIM[2], LIM[3], res)
    GX, GY = np.meshgrid(gx, gy)
    return GX, GY, np.c_[GX.ravel(), GY.ravel()]


def fig_boundaries(Xtr, ytr, Xte, yte):
    GX, GY, G = grid()
    bayes = post1(G).reshape(GX.shape)
    ks = [1, 25, 101]
    names = ["memorises the noise", "about right", "too rigid"]
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.45),
                            gridspec_kw=dict(wspace=0.08))
    bg = ListedColormap(["#DCEBF3", "#FBE0D8"])
    for ax, k, nm in zip(axs, ks, names):
        Z = knn_predict(Xtr, ytr, G, k).reshape(GX.shape)
        ax.contourf(GX, GY, Z, levels=[-0.5, 0.5, 1.5], cmap=bg)
        ax.contour(GX, GY, Z, levels=[0.5], colors=[lm.INK], linewidths=0.7)
        ax.contour(GX, GY, bayes, levels=[0.5], colors=[lm.INK], linewidths=0.9,
                   linestyles=[(0, (2.5, 2))], alpha=0.55)
        for c in (0, 1):
            P = Xtr[ytr == c]
            ax.scatter(P[:, 0], P[:, 1], s=7, color=CCOL[c], lw=0.25, edgecolor="white", zorder=3)
        tr = (knn_predict(Xtr, ytr, Xtr, k) != ytr).mean()
        te = (knn_predict(Xtr, ytr, Xte, k) != yte).mean()
        print(f"k={k}: train {tr:.3f} test {te:.3f}")
        ax.set_title(f"$k = {k}$: {nm}", fontsize=8.5, loc="left")
        ax.text(0.03, 0.03, f"train error {100*tr:.0f}%\ntest error {100*te:.0f}%",
                transform=ax.transAxes, fontsize=7.5, va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xlim(LIM[:2]); ax.set_ylim(LIM[2:]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
    lm.save(fig, __file__, "ch01_knn_boundaries")


def fig_error(Xtr, ytr, Xte, yte):
    ks = np.unique(np.r_[np.arange(1, 30, 2), np.round(np.geomspace(31, 299, 30) / 2) * 2 + 1]).astype(int)
    ks = np.unique(np.r_[ks[ks <= 201], 151])
    tr = np.array([(knn_predict(Xtr, ytr, Xtr, k) != ytr).mean() for k in ks])
    te = np.array([(knn_predict(Xtr, ytr, Xte, k) != yte).mean() for k in ks])
    p = post1(Xte); bayes = np.minimum(p, 1 - p).mean()
    print("Bayes error", round(bayes, 4), "best k", ks[te.argmin()], round(te.min(), 4))
    fig, ax = lm.figure("text", aspect=0.52)
    ax.axhline(bayes, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.text(205, bayes - 0.012, f"best possible\n({100*bayes:.1f}%)", color="#666666", fontsize=7.5, va="top", ha="right")
    ax.axhline(0.5, color=lm.GRAY, lw=0.6, ls=":")
    ax.text(1.06, 0.505, "coin flip", color="#666666", fontsize=7.5, va="bottom")
    ax.plot(ks, te, color=lm.ACCENT, lw=1.8, marker="o", ms=2.3)
    ax.plot(ks, tr, color=lm.BLUE, lw=1.4, marker="o", ms=2.0)
    ax.text(6.5, 0.088, "training error", color=lm.BLUE, fontsize=8.5)
    ax.text(5.0, 0.19, "test error", color=lm.ACCENT, fontsize=8.5)
    kb = ks[te.argmin()]
    lm.annotate(ax, f"lowest test error ($k={kb}$)", (kb, te.min()), (30, 0.025), color=lm.ACCENT)
    lm.annotate(ax, "flexible:\nfits every wiggle", (1, te[0]), (1.25, 0.33), color=lm.INK)
    lm.annotate(ax, "rigid: averages over\nhalf the dataset", (151, te[ks == 151][0]), (12, 0.40), color=lm.INK)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 200]); ax.set_xticklabels(["1", "3", "10", "30", "100", "200"])
    ax.set_xlabel("number of neighbours $k$ (log scale)")
    ax.set_ylabel("error rate")
    ax.set_ylim(0, 0.6); ax.set_xlim(0.9, 230)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]); ax.set_yticklabels(["0%", "10%", "20%", "30%", "40%", "50%"])
    lm.save(fig, __file__, "ch01_knn_error")


def fig_toy():
    # The worked example: five labelled points and a query at (2, 2).
    pts = np.array([[1, 2], [3, 3], [3, 4], [0, 0.5], [1, 4.5]])
    lab = np.array([0, 1, 1, 0, 0]); names = "ABCDE"
    q = np.array([2.0, 2.0])
    d = np.linalg.norm(pts - q, axis=1); order = np.argsort(d)
    print("toy distances", dict(zip(names, d.round(3))))
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.95))
    for k, ls, a in zip([1, 3, 5], ["-", "--", ":"], [-58, -12, -42]):
        r = d[order[k - 1]] + 0.06
        ax.add_patch(Circle(q, r, fill=False, ec=lm.GRAY, lw=0.8, ls=ls))
        ang = np.deg2rad(a)
        ax.text(q[0] + r * np.cos(ang) + 0.02, q[1] + r * np.sin(ang) - 0.02, f"$k{{=}}{k}$",
                fontsize=7, color="#555555", ha="left", va="top")
    for i, (p, c) in enumerate(zip(pts, lab)):
        ax.scatter(*p, s=26, color=CCOL[c], zorder=4, edgecolor="white", lw=0.5)
        ax.text(p[0] - 0.17, p[1] + 0.12, names[i], fontsize=7.5, ha="right", va="bottom")
    ax.scatter(*q, marker="*", s=70, color=lm.INK, zorder=5)
    ax.text(q[0] + 0.15, q[1] - 0.1, "?", fontsize=9, va="top")
    ax.set_xlim(-0.6, 5.1); ax.set_ylim(-0.95, 5.2); ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4]); ax.set_yticks([0, 2, 4])
    ax.tick_params(labelsize=7)
    lm.save(fig, __file__, "ch01_knn_toy")


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = data()
    fig_toy()
    fig_boundaries(Xtr, ytr, Xte, yte)
    fig_error(Xtr, ytr, Xte, yte)
