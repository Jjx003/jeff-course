"""Chapter 7: k-means (Lloyd's algorithm).
ch07_kmeans_steps: Lloyd's algorithm on 150 synthetic points in three blobs,
    from a deliberately poor start; each panel shows one assignment step
    (Voronoi regions of the current centres, points coloured) and the update
    (arrow from old centre to the mean of its points); last panel: the
    objective J after every half-step.
ch07_kmeans_init: local minima. (a) the best solution, (b) a bad local
    minimum, both found by Lloyd's algorithm on the same 5-blob data, and
    (c) the distribution of final J over 300 random-point starts vs 300
    k-means++ starts.
All data synthetic (seeded)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
import lmstyle as lm
import ch07_lib as L

lm.setup(accent="A93226")
COLS = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD]


def light(c, a=0.16):
    r = np.array(to_rgb(c))
    return tuple(1 - a * (1 - r))


def voronoi(ax, C, lim, cols, a=0.16):
    g1 = np.linspace(*lim[0], 500); g2 = np.linspace(*lim[1], 500)
    G1, G2 = np.meshgrid(g1, g2)
    G = np.stack([G1, G2], -1)
    lab = ((G[..., None, :] - C) ** 2).sum(-1).argmin(-1)
    cm = ListedColormap([light(c, a) for c in cols[:len(C)]])
    ax.imshow(lab, origin="lower", extent=(*lim[0], *lim[1]), cmap=cm,
              vmin=-0.5, vmax=len(C) - 0.5, interpolation="nearest", aspect="auto", zorder=0)
    ax.contour(G1, G2, lab, levels=np.arange(len(C)) + 0.5, colors="#9a9a9a",
               linewidths=0.6, zorder=1)


def style(ax, lim, title):
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=8.5, loc="left", pad=3)


def fig_steps():
    rng = np.random.default_rng(7)
    cent = np.array([[0, 0], [4, 0.6], [1.6, 3.4]])
    X = np.vstack([rng.normal(c, 0.75, (50, 2)) for c in cent])
    C0 = np.array([[-0.5, 3.6], [0.6, 3.9], [1.0, 2.6]])
    hist = L.kmeans_history(X, C0)
    print("J after assignments:", [round(h["J"], 1) for h in hist])
    print("J after updates:   ", [round(h["J_upd"], 1) for h in hist])
    lim = ((-2.4, 6.2), (-2.3, 5.6))
    fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.85),
                            gridspec_kw=dict(wspace=0.08, hspace=0.2))
    axs = axs.ravel()
    # (a) start
    ax = axs[0]
    ax.scatter(X[:, 0], X[:, 1], s=6, color="#9a9a9a", lw=0, zorder=2)
    for k, c in enumerate(C0):
        ax.scatter(*c, s=70, marker="X", color=COLS[k], edgecolor="white", lw=0.8, zorder=5)
    style(ax, lim, "(a) start: three centres")
    ax.text(6.0, 4.85, "initial centres\nbunched together", fontsize=7.5, color="#555555", va="center", ha="right")
    shown = [0, 1, 2, len(hist) - 1]
    names = ["(b) iteration 1", "(c) iteration 2", "(d) iteration 3",
             f"(e) iteration {len(hist)}: converged"]
    for ax, t, nm in zip(axs[1:5], shown, names):
        h = hist[t]
        voronoi(ax, h["C"], lim, COLS)
        ax.scatter(X[:, 0], X[:, 1], s=6, c=[COLS[z] for z in h["z"]], lw=0, zorder=2)
        for k in range(3):
            old, new = h["C"][k], h["C_new"][k]
            ax.scatter(*old, s=46, marker="X", facecolor="white", edgecolor=COLS[k], lw=1.1, zorder=5)
            if np.linalg.norm(new - old) > 0.15:
                ax.annotate("", xy=new, xytext=old, zorder=6,
                            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.9, shrinkA=3, shrinkB=3))
            ax.scatter(*new, s=70, marker="X", color=COLS[k], edgecolor="white", lw=0.8, zorder=7)
        style(ax, lim, nm)
    for ax in axs[1:5]:
        ax.text(0.98, 0.03, "hollow: old centre   filled: new", transform=ax.transAxes, ha="right",
                fontsize=7.0, color="#555555",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=8)
    # (f) the objective
    ax = axs[5]
    seq = []
    for h in hist:
        seq += [h["J"], h["J_upd"]]
    xs = np.arange(1, len(seq) + 1) / 2
    ax.plot(xs, seq, color=lm.ACCENT, lw=1.2, zorder=2)
    ax.scatter(xs[0::2], seq[0::2], s=16, color=lm.ACCENT, zorder=3, label="after assign")
    ax.scatter(xs[1::2], seq[1::2], s=16, facecolor="white", edgecolor=lm.ACCENT, lw=1.0, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("iteration", labelpad=1)
    ax.set_ylabel("objective $J$ (log scale)", labelpad=1)
    ax.set_xticks(range(1, len(hist) + 1))
    ax.set_yticks([150, 300, 600, 1200]); ax.set_yticklabels(["150", "300", "600", "1200"])
    ax.minorticks_off()
    ax.set_title("(f) $J$ never goes up", fontsize=8.5, loc="left", pad=3)
    ax.text(0.36, 0.72, "filled: after assign\nhollow: after update", transform=ax.transAxes, fontsize=7.2, color="#555555")
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.06, pos.y0 + 0.045, pos.width - 0.065, pos.height - 0.075])
    lm.save(fig, __file__, "ch07_kmeans_steps")


def fig_init():
    rng = np.random.default_rng(11)
    cent = np.array([[0, 0], [3.2, 0.2], [1.5, 2.7], [5.6, 2.9], [6.1, -0.4]])
    X = np.vstack([rng.normal(c, 0.55, (40, 2)) for c in cent])
    K = 5
    res_rand, res_pp, sols = [], [], []
    for _ in range(300):
        C0 = X[rng.choice(len(X), K, replace=False)]
        C, z, J = L.kmeans(X, C0); res_rand.append(J); sols.append((J, C, z))
        C, z, J = L.kmeans(X, L.kmeanspp_init(X, K, rng)); res_pp.append(J)
    res_rand = np.array(res_rand); res_pp = np.array(res_pp)
    best = min(sols, key=lambda s: s[0])
    Jbest = best[0]
    # a typical bad local minimum: the most common non-optimal value
    bad = [s for s in sols if s[0] > Jbest * 1.3]
    vals, counts = np.unique(np.round([s[0] for s in bad], 1), return_counts=True)
    Jbad = vals[counts.argmax()]
    badsol = [s for s in bad if abs(round(s[0], 1) - Jbad) < 1e-9][0]
    frac_r = np.mean(res_rand < Jbest * 1.001); frac_p = np.mean(res_pp < Jbest * 1.001)
    print(f"best J={Jbest:.1f}, typical bad J={Jbad:.1f}; P(best) random={frac_r:.2f}, ++={frac_p:.2f}")
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42)
    lim = ((-1.8, 7.6), (-2.1, 4.4))
    for i, (s, nm) in enumerate([(best, f"(a) best found: $J = {Jbest:.0f}$"),
                                 (badsol, f"(b) a local minimum: $J = {badsol[0]:.0f}$")]):
        ax = fig.add_subplot(gs[i])
        J, C, z = s
        order = np.argsort(C[:, 0])            # consistent colours left to right
        remap = np.empty(K, int); remap[order] = np.arange(K)
        voronoi(ax, C[order], lim, COLS)
        ax.scatter(X[:, 0], X[:, 1], s=5, c=[COLS[remap[k]] for k in z], lw=0, zorder=2)
        for k in range(K):
            ax.scatter(*C[k], s=55, marker="X", color=COLS[remap[k]], edgecolor="white", lw=0.8, zorder=5)
        style(ax, lim, nm)
    ax = fig.add_subplot(gs[2])
    for i, (res, col, nm) in enumerate([(res_rand, lm.GRAY, "random\nstart"), (res_pp, lm.ACCENT, "k-means++")]):
        jit = rng.uniform(-0.28, 0.28, len(res))
        ax.scatter(i + jit, res, s=4, color=col, alpha=0.55, lw=0)
    ax.axhline(Jbest, color=lm.INK, lw=0.6, ls=":", zorder=0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["random", "k-means++"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("final $J$", labelpad=1)
    ax.set_title("(c) 300 runs of each start", fontsize=8.5, loc="left", pad=3)
    ax.text(0, Jbest - 32, f"{100*frac_r:.0f}% best", ha="center", fontsize=7.5, color="#555555")
    ax.text(1, Jbest - 32, f"{100*frac_p:.0f}% best", ha="center", fontsize=7.5, color=lm.ACCENT)
    ax.set_ylim(Jbest - 55, max(res_rand.max(), res_pp.max()) + 25)
    lm.save(fig, __file__, "ch07_kmeans_init")


if __name__ == "__main__":
    fig_steps()
    fig_init()
