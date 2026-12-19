"""Chapter 1: customers as points (table -> scatter) and the effect of units
on 'who is my nearest neighbour' (raw vs standardised features).
Synthetic data: three made-up customer segments, seeded RNG."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle

lm.setup(accent="1A5276")


def make_customers(seed=4):
    rng = np.random.default_rng(seed)
    segs = [  # (n, age mean, age sd, spend mean, spend sd)
        (110, 23, 3.0, 1700, 650),
        (120, 40, 7.0, 6700, 1700),
        (100, 67, 5.0, 2800, 850)]
    X, lab = [], []
    for k, (n, am, asd, sm, ssd) in enumerate(segs):
        a = np.clip(rng.normal(am, asd, n), 18, 85)
        s = np.clip(rng.normal(sm, ssd, n), 10, None)
        X.append(np.c_[a, s]); lab += [k] * n
    return np.vstack(X), np.array(lab)


X, lab = make_customers()
SEGCOL = [lm.CORAL, lm.ACCENT, lm.GREEN]
SEGNAME = ["students", "professionals", "retirees"]
TABLE = np.array([[24, 2150], [45, 7300], [68, 2460], [21, 1140], [36, 5280]])


def fig_customers():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.5))
    # table on the left
    axT = fig.add_axes([0.0, 0.0, 0.27, 1.0]); axT.axis("off")
    axT.set_xlim(0, 1); axT.set_ylim(0, 1)
    y0 = 0.80; dy = 0.115
    axT.text(0.10, y0 + 0.02, "customer", fontsize=8, fontweight="bold", va="bottom")
    axT.text(0.55, y0 + 0.02, "age", fontsize=8, fontweight="bold", va="bottom", ha="center")
    axT.text(0.86, y0 + 0.02, "spend (\\$/yr)", fontsize=8, fontweight="bold", va="bottom", ha="center")
    axT.plot([0.05, 1.0], [y0, y0], color=lm.INK, lw=0.6)
    for i, (a, s) in enumerate(TABLE):
        y = y0 - (i + 0.6) * dy
        axT.text(0.10, y, f"#{i+1}", fontsize=8, va="center", color=lm.CORAL if i == 0 else lm.INK)
        axT.text(0.55, y, f"{a}", fontsize=8, va="center", ha="center")
        axT.text(0.86, y, f"{s}", fontsize=8, va="center", ha="center")
    axT.plot([0.05, 1.0], [y0 - 5.2 * dy, y0 - 5.2 * dy], color=lm.INK, lw=0.6)
    axT.text(0.52, y0 - 5.7 * dy, r"$\vdots$  (330 rows)", fontsize=8, ha="center", va="top", color=lm.GRAY)
    # scatter on the right
    ax = fig.add_axes([0.385, 0.17, 0.605, 0.78])
    for k in range(3):
        P = X[lab == k]
        ax.scatter(P[:, 0], P[:, 1], s=6, color=SEGCOL[k], alpha=0.45, lw=0)
    for i, (a, s) in enumerate(TABLE):
        ax.scatter([a], [s], s=26, facecolor="white", edgecolor=lm.INK, lw=1.0, zorder=5)
        ax.text(a + 1.3, s + 260, f"#{i+1}", fontsize=7.5, zorder=6)
    ax.annotate("", xy=(24, 2150), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=1.4, shrinkA=0, shrinkB=3))
    ax.text(2, 2900, r"$\mathbf{x}_1 = (24,\,2150)$", color=lm.CORAL, fontsize=8, ha="left")
    for k, (xx, yy) in enumerate([(23, 4100), (40, 10900), (68, 5000)]):
        ax.text(xx, yy, SEGNAME[k], color=SEGCOL[k], fontsize=8.5, ha="center", fontweight="bold")
    ax.set_xlim(0, 85); ax.set_ylim(0, 12000)
    ax.set_xlabel("age (years)"); ax.set_ylabel("annual spend (\\$)")
    lm.save(fig, __file__, "ch01_customers")


def knn(Z, q, k):
    d = np.sqrt(((Z - q) ** 2).sum(1))
    idx = np.argsort(d)[:k]
    return idx, d[idx[-1]]


def fig_scaling():
    q = np.array([30.0, 2700.0])
    k = 12
    mu, sd = X.mean(0), X.std(0)
    print("mean", mu.round(1), "sd", sd.round(1))
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                            gridspec_kw=dict(wspace=0.3))
    # raw units
    idx, r = knn(X, q, k)
    print("raw radius", round(r, 1), "ages of raw neighbours", np.sort(X[idx, 0]).round(0))
    ax = axs[0]
    ax.scatter(X[:, 0], X[:, 1], s=5, color=lm.GRAY, alpha=0.35, lw=0)
    ax.scatter(X[idx, 0], X[idx, 1], s=14, color=lm.CORAL, zorder=4, lw=0)
    ax.add_patch(Ellipse(q, 2 * r, 2 * r, fill=True, fc=lm.CORAL, alpha=0.13, ec=lm.CORAL, lw=0.9, zorder=3))
    ax.scatter(*q, marker="*", s=90, color=lm.ACCENT, zorder=6, edgecolor="white", lw=0.5)
    ax.text(q[0], q[1] - 800, "you", color=lm.ACCENT, fontsize=8, ha="center", va="top", fontweight="bold")
    ax.set_xlim(10, 85); ax.set_ylim(0, 12000)
    ax.set_xlabel("age (years)"); ax.set_ylabel("annual spend (\\$)")
    ax.set_title("(a) raw units: age barely counts", fontsize=8.5, loc="left")
    # standardised
    Z = (X - mu) / sd; zq = (q - mu) / sd
    idx2, r2 = knn(Z, zq, k)
    print("std radius", round(r2, 3), "ages of std neighbours", np.sort(X[idx2, 0]).round(0))
    ax = axs[1]
    ax.scatter(Z[:, 0], Z[:, 1], s=5, color=lm.GRAY, alpha=0.35, lw=0)
    ax.scatter(Z[idx2, 0], Z[idx2, 1], s=14, color=lm.CORAL, zorder=4, lw=0)
    ax.add_patch(Circle(zq, r2, fill=True, fc=lm.CORAL, alpha=0.08, ec=lm.CORAL, lw=0.9, zorder=3))
    ax.scatter(*zq, marker="*", s=90, color=lm.ACCENT, zorder=6, edgecolor="white", lw=0.5)
    ax.text(zq[0], zq[1] - 0.42, "you", color=lm.ACCENT, fontsize=8, ha="center", va="top", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-1.9, 2.5); ax.set_ylim(-1.7, 3.0)
    ax.set_xlabel("age (standardised)"); ax.set_ylabel("spend (standardised)")
    ax.set_title("(b) standardised: both features count", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch01_scaling")


if __name__ == "__main__":
    fig_customers()
    fig_scaling()
