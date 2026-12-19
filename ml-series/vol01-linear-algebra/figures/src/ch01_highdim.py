"""Chapter 1: the strange geometry of high dimensions.
 - grid_fill: the same 20 random points fill fewer and fewer grid cells as D grows
 - ball_cube: fraction of the cube inside the inscribed ball (exact + Monte Carlo),
              and fraction of the cube's volume within 1% of its surface
 - distance_concentration: pairwise distances between random points bunch up
All numbers are computed here (seeded RNG)."""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

lm.setup(accent="1A5276")
N_PTS, BINS = 20, 5


def fig_grid_fill():
    rng = np.random.default_rng(12)
    P = rng.uniform(0, 1, (N_PTS, 3))
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
    fracs = []
    # 1-D
    ax = fig.add_axes([0.0, 0.25, 0.27, 0.5])
    cells = np.floor(P[:, 0] * BINS).astype(int)
    occ = set(cells)
    for c in range(BINS):
        ax.add_patch(Rectangle((c / BINS, 0), 1 / BINS, 0.2,
                               fc=lm.ACCENT if c in occ else "white", alpha=0.25 if c in occ else 1,
                               ec="#AAAAAA", lw=0.6))
    ax.scatter(P[:, 0], np.full(N_PTS, 0.1), s=10, color=lm.CORAL, zorder=5)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.3, 0.5); ax.axis("off")
    fracs.append(len(occ) / BINS)
    fig.text(0.135, 0.02, f"$D=1$: {len(occ)} of {BINS} cells filled", ha="center", fontsize=8)
    # 2-D
    ax = fig.add_axes([0.33, 0.12, 0.25, 0.86])
    cells = set(map(tuple, np.floor(P[:, :2] * BINS).astype(int)))
    for i in range(BINS):
        for j in range(BINS):
            on = (i, j) in cells
            ax.add_patch(Rectangle((i / BINS, j / BINS), 1 / BINS, 1 / BINS,
                                   fc=lm.ACCENT if on else "white", alpha=0.25 if on else 1,
                                   ec="#AAAAAA", lw=0.6))
    ax.scatter(P[:, 0], P[:, 1], s=10, color=lm.CORAL, zorder=5)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal"); ax.axis("off")
    fracs.append(len(cells) / BINS ** 2)
    fig.text(0.455, 0.02, f"$D=2$: {len(cells)} of {BINS**2} cells filled", ha="center", fontsize=8)
    # 3-D
    ax = fig.add_axes([0.63, 0.06, 0.37, 0.98], projection="3d")
    cells = set(map(tuple, np.floor(P * BINS).astype(int)))
    filled = np.zeros((BINS,) * 3, bool)
    for c in cells:
        filled[c] = True
    g = np.linspace(0, 1, BINS + 1)
    ax.voxels(g[:, None, None] * np.ones((1, BINS + 1, BINS + 1)),
              g[None, :, None] * np.ones((BINS + 1, 1, BINS + 1)),
              g[None, None, :] * np.ones((BINS + 1, BINS + 1, 1)),
              filled, facecolors=lm.ACCENT + "40", edgecolors="#55555540", lw=0.3)
    # wireframe cube outline + grid lines on three back faces
    for t in g:
        ax.plot([t, t], [1, 1], [0, 1], color="#CCCCCC", lw=0.4)
        ax.plot([0, 1], [1, 1], [t, t], color="#CCCCCC", lw=0.4)
        ax.plot([0, 0], [t, t], [0, 1], color="#CCCCCC", lw=0.4)
        ax.plot([0, 0], [0, 1], [t, t], color="#CCCCCC", lw=0.4)
        ax.plot([t, t], [0, 1], [0, 0], color="#CCCCCC", lw=0.4)
        ax.plot([0, 1], [t, t], [0, 0], color="#CCCCCC", lw=0.4)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=8, color=lm.CORAL, depthshade=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    ax.view_init(elev=20, azim=-60); ax.set_box_aspect((1, 1, 1), zoom=0.92)
    ax.set_axis_off()
    fracs.append(len(cells) / BINS ** 3)
    fig.text(0.815, 0.02, f"$D=3$: {len(cells)} of {BINS**3} cells filled", ha="center", fontsize=8)
    print("grid fill fractions", fracs)
    for D in [1, 2, 3, 10]:
        print(D, "expected filled fraction", 1 - (1 - BINS ** -D) ** N_PTS)
    lm.save(fig, __file__, "ch01_grid_fill")


def ball_fraction(D):
    """Exact volume of the unit-radius D-ball divided by the volume (2^D) of the cube [-1,1]^D."""
    return math.pi ** (D / 2) / math.gamma(D / 2 + 1) / 2 ** D


def fig_ball_cube():
    rng = np.random.default_rng(0)
    Ds = np.arange(1, 21)
    exact = np.array([ball_fraction(D) for D in Ds])
    mcD = np.arange(1, 13)
    mc = []
    M = 400_000
    for D in mcD:
        pts = rng.uniform(-1, 1, (M, D))
        mc.append(((pts ** 2).sum(1) <= 1).mean())
    mc = np.array(mc)
    for D, e, m in zip(mcD, exact, mc):
        print(f"D={D:2d} exact={e:.5f} monte-carlo={m:.5f}")
    print("D=20 exact", exact[-1])
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(wspace=0.33))
    ax = axs[0]
    ax.semilogy(Ds, exact, color=lm.ACCENT, lw=1.6, zorder=3)
    ax.scatter(mcD, mc, s=18, facecolor="white", edgecolor=lm.CORAL, lw=1.1, zorder=4)
    ax.set_xlabel("dimension $D$"); ax.set_ylabel("fraction of cube inside ball")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(1e-8, 2)
    lm.annotate(ax, r"$D=2$: $\pi/4\approx 0.79$", xy=(2, exact[1]), xytext=(5.2, 0.5), color=lm.INK)
    lm.annotate(ax, r"$D=10$: $0.0025$", xy=(10, exact[9]), xytext=(12.6, 0.06), color=lm.INK)
    lm.annotate(ax, "Monte Carlo", xy=(12, mc[-1]), xytext=(14.2, 1.5e-3), color=lm.CORAL)
    ax.text(16.6, ball_fraction(15.2), "exact", color=lm.ACCENT, fontsize=8, ha="left", va="center")
    # tiny inset: circle in square
    ins = ax.inset_axes([0.06, 0.06, 0.22, 0.33])
    ins.add_patch(Rectangle((-1, -1), 2, 2, fc="white", ec=lm.GRAY, lw=0.7))
    ins.add_patch(Circle((0, 0), 1, fc=lm.ACCENT, alpha=0.18, ec=lm.ACCENT, lw=0.7))
    ins.set_xlim(-1.05, 1.05); ins.set_ylim(-1.05, 1.05); ins.set_aspect("equal"); ins.axis("off")
    ax.set_title("(a) the ball inside the cube vanishes", fontsize=8.5, loc="left")
    # shell
    ax = axs[1]
    Dd = np.logspace(0, 3, 300)
    shell = 1 - 0.98 ** Dd
    ax.semilogx(Dd, shell, color=lm.ACCENT, lw=1.8)
    ax.fill_between(Dd, 0, shell, color=lm.ACCENT, alpha=0.07)
    for D in [1, 10, 100, 1000]:
        f = 1 - 0.98 ** D
        ax.scatter([D], [f], s=16, color=lm.CORAL, zorder=4)
        print(f"shell D={D}: {f:.4f}")
    ax.text(1.15, 0.08, "2%", fontsize=7.5, color=lm.INK)
    ax.text(11.5, 0.15, "18%", fontsize=7.5, color=lm.INK)
    ax.text(70, 0.92, "87%", fontsize=7.5, color=lm.INK, ha="right")
    ax.text(900, 0.91, r"$\approx\!100\%$", fontsize=7.5, color=lm.INK, ha="right")
    ax.set_ylim(0, 1.05); ax.set_xlim(1, 1200)
    ax.set_xlabel("dimension $D$"); ax.set_ylabel("fraction of volume in outer skin")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_title("(b) almost all volume is near the surface", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch01_ball_cube")


def fig_distance_concentration():
    rng = np.random.default_rng(1)
    Ds = [2, 10, 100, 1000]
    n = 400
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.85), sharey=False,
                            gridspec_kw=dict(wspace=0.12))
    for ax, D in zip(axs, Ds):
        P = rng.uniform(0, 1, (n, D))
        sq = (P ** 2).sum(1)
        d2 = sq[:, None] + sq[None, :] - 2 * P @ P.T
        iu = np.triu_indices(n, 1)
        d = np.sqrt(np.maximum(d2[iu], 0))
        r = d / d.mean()
        ratio = (d.max() - d.min()) / d.min()
        print(f"D={D}: mean dist {d.mean():.3f} (sqrt(D/6)={math.sqrt(D/6):.3f}), "
              f"min/mean {d.min()/d.mean():.3f}, max/mean {d.max()/d.mean():.3f}, (max-min)/min {ratio:.2f}")
        ax.hist(r, bins=np.linspace(0, 2.2, 221), color=lm.ACCENT, alpha=0.85, lw=0, histtype="stepfilled")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 2.2); ax.set_xticks([0, 1, 2])
        ax.axvline(1, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
        ax.set_title(f"$D={D}$\n" + f"closest/farthest $= {d.min()/d.max():.2g}$", fontsize=8, linespacing=1.4)
        print("closest/farthest", round(d.min()/d.max(), 4))
        ax.set_xlabel("distance / average", fontsize=7.5)
    lm.save(fig, __file__, "ch01_distance_concentration")


if __name__ == "__main__":
    fig_grid_fill()
    fig_ball_cube()
    fig_distance_concentration()
