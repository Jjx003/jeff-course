"""Chapter 1: the three kinds of feedback. (a) supervised: labelled points and
a boundary learned from them (15-nearest-neighbour rule); (b) unsupervised:
unlabelled points, grouped by k-means (3 clusters, run here); (c) reinforcement:
an agent's trajectory in a small grid world with rewards. All data synthetic."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch
import lmstyle as lm
from ch01_knn import sample, knn_predict, CCOL

lm.setup(accent="A93226")


def kmeans(X, k, rng, iters=50):
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[a == j].mean(0) for j in range(k)])
    return a, C


fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25),
                        gridspec_kw=dict(wspace=0.12))

# (a) supervised
ax = axs[0]
X, y = sample(90, np.random.default_rng(7))
g = np.linspace(-3, 3.2, 250); GX, GY = np.meshgrid(g, g)
Z = knn_predict(X, y, np.c_[GX.ravel(), GY.ravel()], 15).reshape(GX.shape)
ax.contourf(GX, GY, Z, levels=[-0.5, 0.5, 1.5], cmap=ListedColormap(["#E6F0F6", "#FBE7E1"]))
ax.contour(GX, GY, Z, levels=[0.5], colors=[lm.INK], linewidths=0.7)
for c, m in ((0, "o"), (1, "o")):
    P = X[y == c]
    ax.scatter(P[:, 0], P[:, 1], s=11, color=CCOL[c], edgecolor="white", lw=0.3, zorder=3)
q = np.array([2.35, 2.45])
ax.scatter(*q, marker="*", s=80, color=lm.INK, zorder=5)
ax.text(q[0] - 0.15, q[1] + 0.2, "new: which class?", fontsize=7.5, ha="right", va="bottom",
        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax.set_title("(a) supervised", fontsize=8.5, loc="left")
ax.set_xlabel("examples come with answers", fontsize=7.5, color="#555555")

# (b) unsupervised
ax = axs[1]
rng = np.random.default_rng(3)
cent = np.array([[-1.6, 1.2], [1.4, 1.6], [0.2, -1.5]])
Xu = np.vstack([c + rng.normal(0, [0.55, 0.45], (40, 2)) for c in cent])
a, C = kmeans(Xu, 3, np.random.default_rng(0))
ucol = [lm.PURPLE, lm.GREEN, lm.GOLD]
for j in range(3):
    P = Xu[a == j]
    ax.scatter(P[:, 0], P[:, 1], s=11, color=lm.GRAY, alpha=0.85, edgecolor="white", lw=0.3, zorder=3)
    # outline: an ellipse at 2.2 standard deviations of the found group
    mu = P.mean(0); cov = np.cov(P.T); w, V = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 200)
    E = mu[:, None] + V @ (2.3 * np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
    ax.fill(E[0], E[1], color=ucol[j], alpha=0.12, lw=0)
    ax.plot(E[0], E[1], color=ucol[j], lw=1.0, ls=(0, (3, 2)))
    if mu[1] > 0:     # upper groups: label just below the outline
        ax.text(mu[0], E[1].min() - 0.08, f"group {j+1}?", color=ucol[j], fontsize=7.5, ha="center", va="top")
    else:             # lower group: label to its right
        ax.text(E[0].max() + 0.1, mu[1], f"group {j+1}?", color=ucol[j], fontsize=7.5, ha="left", va="center")
ax.set_title("(b) unsupervised", fontsize=8.5, loc="left")
ax.set_xlabel("no answers: find the structure", fontsize=7.5, color="#555555")

for ax in axs[:2]:
    ax.set_xlim(-3, 3.2); ax.set_ylim(-3, 3.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)

# (c) reinforcement: 5 x 5 grid world
ax = axs[2]
W, H = 5, 5
walls = {(1, 1), (2, 3), (3, 1)}
goal, pit, start = (4, 4), (4, 2), (0, 0)
for i in range(W):
    for j in range(H):
        fc = "white"
        if (i, j) in walls: fc = "#D5D8DC"
        if (i, j) == goal: fc = "#DFF1E4"
        if (i, j) == pit: fc = "#FBE0D8"
        ax.add_patch(Rectangle((i, j), 1, 1, fc=fc, ec="#BBBBBB", lw=0.6))
ax.text(goal[0] + 0.5, goal[1] + 0.5, "+1", ha="center", va="center", fontsize=10, color=lm.GREEN, fontweight="bold")
ax.text(pit[0] + 0.5, pit[1] + 0.5, "$-1$", ha="center", va="center", fontsize=10, color=lm.CORAL, fontweight="bold")
path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (3, 3), (3, 4), (4, 4)]
P = np.array(path) + 0.5
PL = P.copy(); PL[-1, 0] -= 0.3      # stop short of the "+1" label
ax.plot(PL[:, 0], PL[:, 1], color=lm.ACCENT, lw=1.3, solid_capstyle="round", zorder=3)
for (x0, y0), (x1, y1) in zip(P[:-1], P[1:]):        # one arrowhead per step, mid-cell edge
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ax.annotate("", xy=(xm + 0.12 * (x1 - x0), ym + 0.12 * (y1 - y0)),
                xytext=(xm - 0.12 * (x1 - x0), ym - 0.12 * (y1 - y0)),
                arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.0, mutation_scale=8), zorder=4)
ax.scatter(*P[0], s=45, color=lm.ACCENT, zorder=5)
ax.text(P[0][0] + 0.0, P[0][1] - 0.32, "start", fontsize=7, ha="center", va="top", color=lm.ACCENT)
for (i, j) in [(1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (3, 3), (3, 4)]:   # reward received on entering
    ax.text(i + 0.8, j + 0.8, "0", fontsize=7, ha="center", va="center", color="#888888")
ax.set_xlim(-0.3, 5.35); ax.set_ylim(-0.75, 5.05); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(c) reinforcement", fontsize=8.5, loc="left")
ax.text(2.5, -0.33, "act, and learn from rewards", fontsize=7.5, color="#555555", ha="center", va="top")
lm.save(fig, __file__, "ch01_kinds")
