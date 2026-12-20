"""Chapter 3: the probability simplex.
Figures:
  ch03_simplex    every categorical distribution over 3 outcomes is a point
                  in a triangle; a few examples with their bar charts
  ch03_dirichlet  Dirichlet densities on the triangle for four alphas, with
                  samples (seeded)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(2003)

# corners of the triangle: outcome 1 bottom-left, 2 bottom-right, 3 top
C = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def to_xy(th):
    th = np.atleast_2d(th)
    return th @ C


def draw_triangle(ax, labels=True, lw=0.9, fs=8):
    ax.plot(*np.vstack([C, C[:1]]).T, color="#555555", lw=lw, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_simplex():
    fig, ax = lm.figure("text", aspect=0.78)
    draw_triangle(ax)
    # faint grid lines theta_k = const
    for t in np.arange(0.2, 1.0, 0.2):
        for k in range(3):
            a, b = [j for j in range(3) if j != k]
            p1 = np.zeros(3); p1[k] = t; p1[a] = 1 - t
            p2 = np.zeros(3); p2[k] = t; p2[b] = 1 - t
            xy = to_xy(np.vstack([p1, p2]))
            ax.plot(xy[:, 0], xy[:, 1], color="#DDDDDD", lw=0.5, zorder=1)
    names = ["mat", "sofa", "roof"]
    cols = [A, lm.BLUE, lm.GOLD]
    off = [(-0.06, -0.06), (0.06, -0.06), (0, 0.06)]
    for k in range(3):
        ha = ["right", "left", "center"][k]
        ax.text(C[k, 0] + off[k][0], C[k, 1] + off[k][1],
                f"always ``{names[k]}''".replace("``", "\u201c").replace("''", "\u201d"),
                ha=ha, va="center", fontsize=8, color=cols[k])
        e = np.zeros(3); e[k] = 1
        ax.scatter(*C[k], s=22, color=cols[k], zorder=5)
    lab = ["one-hot (1,0,0)", "one-hot (0,1,0)", "one-hot (0,0,1)"]
    ax.text(C[0, 0] - 0.06, C[0, 1] - 0.115, lab[0], ha="right", fontsize=7, color="#777777")
    ax.text(C[1, 0] + 0.06, C[1, 1] - 0.115, lab[1], ha="left", fontsize=7, color="#777777")
    ax.text(C[2, 0], C[2, 1] + 0.115, lab[2], ha="center", fontsize=7, color="#777777")

    examples = [
        (np.array([1 / 3, 1 / 3, 1 / 3]), (0.5, 0.60), "uniform: no idea", 0.25),
        (np.array([0.5, 0.3, 0.2]), (-0.20, 0.50), r"$\boldsymbol{\theta}=(0.5,\,0.3,\,0.2)$", 0.33),
        (np.array([0.1, 0.8, 0.1]), (1.20, 0.50), "fairly sure: sofa", 0.25),
        (np.array([0.45, 0.45, 0.10]), (0.5, -0.20), "torn between two", 0.25),
    ]
    from matplotlib.patches import FancyBboxPatch
    for th, (bx, by), text, bw in examples:
        x, y = to_xy(th)[0]
        w, h = 0.20, 0.15
        ax.plot([x, bx], [y, by], color=lm.CORAL, lw=0.7, alpha=0.8, zorder=3)
        ax.scatter([x], [y], s=34, color=lm.CORAL, zorder=6, edgecolor="white", lw=0.8)
        ax.add_patch(FancyBboxPatch((bx - bw / 2, by - h / 2 - 0.085), bw, h + 0.11,
                                    boxstyle="round,pad=0,rounding_size=0.025",
                                    fc="white", ec="#BBBBBB", lw=0.6, zorder=4))
        ins = ax.inset_axes([bx - w / 2, by - h / 2 + 0.005, w, h], transform=ax.transData, zorder=5)
        ins.bar(range(3), th, color=cols, width=0.72)
        ins.set_ylim(0, 1); ins.set_xlim(-0.6, 2.6); ins.set_xticks([]); ins.set_yticks([])
        for sp in ["left", "top", "right"]:
            ins.spines[sp].set_visible(False)
        ins.spines["bottom"].set_linewidth(0.5)
        ins.patch.set_alpha(0)
        ax.text(bx, by - h / 2 - 0.02, text, ha="center", va="top", fontsize=7.5,
                color=lm.INK, zorder=6)
    ax.set_xlim(-0.42, 1.42); ax.set_ylim(-0.36, 1.03)
    lm.save(fig, __file__, "ch03_simplex")


def dirichlet_panel(ax, alpha, title):
    # triangular mesh over the simplex (stay slightly inside to avoid infinities)
    n = 120
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            pts.append((i / n, j / n, 1 - i / n - j / n))
    P = np.array(pts)
    eps = 2e-3
    P = np.clip(P, eps, None); P = P / P.sum(1, keepdims=True)
    xy = to_xy(P)
    dens = stats.dirichlet.pdf(P.T, alpha)
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    vmax = 19.0
    cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#CFE8D7", A, "#0B3D20"])
    from matplotlib.colors import PowerNorm
    levels = vmax * np.linspace(0, 1, 24) ** 2
    ax.tricontourf(tri, np.minimum(dens, vmax * 0.999), levels=levels,
                   cmap=cmap, zorder=0, norm=PowerNorm(0.5, vmin=0, vmax=vmax))
    s = rng.dirichlet(alpha, size=90)
    sx = to_xy(s)
    ax.scatter(sx[:, 0], sx[:, 1], s=3.2, color=lm.CORAL, alpha=0.9, lw=0, zorder=3)
    draw_triangle(ax, lw=0.7)
    ax.set_title(title, fontsize=8.5, loc="center", pad=2)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.09, 0.97)


def fig_dirichlet():
    alphas = [((1, 1, 1), r"(a) $\boldsymbol{\alpha}=(1,1,1)$"),
              ((5, 5, 5), r"(b) $\boldsymbol{\alpha}=(5,5,5)$"),
              ((0.4, 0.4, 0.4), r"(c) $\boldsymbol{\alpha}=(0.4,0.4,0.4)$"),
              ((9, 4, 2), r"(d) $\boldsymbol{\alpha}=(9,4,2)$")]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.85))
    for ax, (al, t) in zip(axes, alphas):
        dirichlet_panel(ax, np.array(al, float), t)
    # corner labels on first panel only
    ax = axes[0]
    for k, (dx, dy, ha) in enumerate([(-0.02, -0.06, "center"), (0.02, -0.06, "center"),
                                      (0.0, 0.05, "center")]):
        pass
    for ax in axes:
        ax.text(C[0, 0] - 0.02, -0.065, r"$\theta_1\!=\!1$", ha="left", va="center", fontsize=7, color="#555555")
        ax.text(C[1, 0] + 0.02, -0.065, r"$\theta_2\!=\!1$", ha="right", va="center", fontsize=7, color="#555555")
        ax.text(C[2, 0] + 0.05, C[2, 1] - 0.01, r"$\theta_3\!=\!1$", ha="left", va="center", fontsize=7, color="#555555")
    fig.tight_layout(w_pad=0.4)
    lm.save(fig, __file__, "ch03_dirichlet")


if __name__ == "__main__":
    fig_simplex()
    fig_dirichlet()
