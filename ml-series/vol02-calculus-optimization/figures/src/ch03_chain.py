"""Chapter 3, Section 1: the chain rule.
Figures: ch03_path (walking a path across a landscape), ch03_composition
(composing two local linear maps), ch03_long_chain (products of many Jacobians)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import lmstyle as lm

lm.setup(accent="6C3483")
TERRAIN = LinearSegmentedColormap.from_list(
    "lm_terrain", ["#F4F1F8", "#D9CCE6", "#B39BCB", "#8A63A8", "#6C3483", "#3F1D4F"])


def arrow(ax, start, end, color, lw=1.6, z=6, hw=0.3, hl=0.6):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


# ----------------------------------------------------------------------
def fig_path():
    """h(x, y) = 10 - x^2 - 2y^2 walked along the unit circle."""
    h = lambda x, y: 10 - x ** 2 - 2 * y ** 2
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    ax = fig.add_axes([0.035, 0.13, 0.40, 0.78])
    xs = np.linspace(-1.75, 1.75, 300)
    ys = np.linspace(-1.4, 1.4, 300)
    X, Y = np.meshgrid(xs, ys)
    Z = h(X, Y)
    levels = np.arange(6.5, 10.0, 0.5)
    bounds = np.concatenate([[5.0], levels, [10.1]])
    ax.contourf(X, Y, Z, levels=bounds, cmap=TERRAIN, norm=BoundaryNorm(bounds, TERRAIN.N), alpha=0.5)
    cs = ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=0.45, alpha=0.7)
    ax.clabel(cs, levels=[7.0, 8.0, 9.0], fontsize=6.5, fmt="%g", inline_spacing=2)
    tt = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(tt), np.sin(tt), color=lm.INK, lw=1.3, zorder=4)
    for t0 in [0.45 + np.pi / 2, 0.45 + np.pi, 0.45 + 3 * np.pi / 2]:
        p = np.array([np.cos(t0), np.sin(t0)]); v = np.array([-np.sin(t0), np.cos(t0)])
        arrow(ax, p - 0.06 * v, p + 0.06 * v, lm.INK, lw=1.0, hw=0.35, hl=0.7, z=4)
    t = np.pi / 4
    P = np.array([np.cos(t), np.sin(t)])
    V = np.array([-np.sin(t), np.cos(t)])
    G = np.array([-2 * P[0], -4 * P[1]])
    arrow(ax, P, P + 0.75 * V, lm.BLUE, lw=1.8)
    arrow(ax, P, P + 0.25 * G, lm.CORAL, lw=1.8)
    ax.plot(*P, "o", ms=5, mfc="white", mec=lm.INK, mew=1.1, zorder=7)
    ax.text(P[0] + 0.75 * V[0] - 0.17, P[1] + 0.75 * V[1] - 0.04,
            r"$\mathbf{x}'(t)$", color=lm.BLUE, fontsize=9, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    ax.text(P[0] + 0.25 * G[0] - 0.12, P[1] + 0.25 * G[1] - 0.02,
            r"$\nabla h$", color=lm.CORAL, fontsize=9, ha="right", va="center")
    ax.text(P[0] + 0.12, P[1] - 0.02, r"$t=\pi/4$", fontsize=7.5, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax.text(-0.72, -0.86, "path", fontsize=7.5, color=lm.INK, rotation=45, ha="center")
    ax.set_aspect("equal"); ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.4, 1.4)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
    fig.text(0.02, 0.98, "(a) the walk, seen from above", fontsize=8.5, va="top")

    ax = fig.add_axes([0.56, 0.17, 0.42, 0.72])
    ht = 9 - np.sin(tt) ** 2
    ax.plot(tt, ht, color=lm.ACCENT, lw=1.8)
    h0 = 9 - np.sin(t) ** 2
    s = np.linspace(t - 0.33, t + 0.55, 2)
    ax.plot(s, h0 - (s - t), color=lm.CORAL, lw=1.2, ls="--")
    ax.plot(t, h0, "o", ms=5, mfc="white", mec=lm.INK, mew=1.1, zorder=5)
    lm.annotate(ax, "slope $= \\nabla h\\cdot\\mathbf{x}'(t) = -1$", xy=(t - 0.25, h0 + 0.25),
                xytext=(0.12, 9.13), color=lm.CORAL)
    ax.text(2 * np.pi - 0.05, 9.04, r"$h(t) = 10 - \cos^2 t - 2\sin^2 t$", fontsize=8,
            ha="right", va="bottom", color=lm.ACCENT)
    ax.set_xlim(0, 2 * np.pi); ax.set_ylim(7.85, 9.25)
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_yticks([8, 8.5, 9])
    ax.set_xlabel("time $t$", labelpad=1); ax.set_ylabel("height", labelpad=2)
    fig.text(0.53, 0.98, "(b) the height you feel, as time passes", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch03_path")


# ----------------------------------------------------------------------
def fig_composition():
    f = lambda x1, x2: (x1 ** 2 - x2, x1 * x2)
    g = lambda u1, u2: (u1 * u2, u1 + u2 ** 2)
    x0 = np.array([1.0, 2.0])
    Jf = np.array([[2.0, -1.0], [2.0, 1.0]])
    Jg = np.array([[2.0, -1.0], [1.0, 4.0]])
    J = Jg @ Jf
    eps = 0.12          # half-width of the little square
    n = 5               # grid lines per direction
    lines_v = [(np.full(60, x0[0] + a), x0[1] + np.linspace(-eps, eps, 60)) for a in np.linspace(-eps, eps, n)]
    lines_h = [(x0[0] + np.linspace(-eps, eps, 60), np.full(60, x0[1] + b)) for b in np.linspace(-eps, eps, n)]
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * eps

    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.35))
    plt.subplots_adjust(left=0.06, right=0.99, bottom=0.15, top=0.86, wspace=0.42)
    centers = [x0, np.array(f(*x0)), np.array(g(*f(*x0)))]
    mats = [np.eye(2), Jf, J]
    maps = [lambda a, b: (a, b), f, lambda a, b: g(*f(a, b))]
    titles = [r"(a) input $\mathbf{x}$ near $(1,2)$", r"(b) after $\mathbf{f}$: $\mathbf{u}$ near $(-1,2)$",
              r"(c) after $\mathbf{g}$: $\mathbf{z}$ near $(-2,3)$"]
    spans = [0.2, 0.55, 1.8]
    for ax, c, M, mp, ttl, sp in zip(axes, centers, mats, maps, titles, spans):
        for (a, b) in lines_v + lines_h:
            ua, ub = mp(a, b)
            ax.plot(ua, ub, color=lm.ACCENT, lw=0.7, alpha=0.8)
        # highlight the boundary of the true image
        bx = np.concatenate([x0[0] + np.linspace(-eps, eps, 50), np.full(50, x0[0] + eps),
                             x0[0] + np.linspace(eps, -eps, 50), np.full(50, x0[0] - eps)])
        by = np.concatenate([np.full(50, x0[1] - eps), x0[1] + np.linspace(-eps, eps, 50),
                             np.full(50, x0[1] + eps), x0[1] + np.linspace(eps, -eps, 50)])
        ua, ub = mp(bx, by)
        ax.fill(ua, ub, color=lm.GOLD, alpha=0.28, lw=0)
        ax.plot(ua, ub, color=lm.GOLD, lw=1.3)
        P = c[None, :] + sq @ M.T
        ax.plot(P[:, 0], P[:, 1], color=lm.INK, lw=1.0, ls=(0, (3, 2)))
        # column vectors of the accumulated Jacobian (images of e1, e2 scaled by eps)
        for col, colr in zip(M.T, [lm.BLUE, lm.CORAL]):
            arrow(ax, c, c + eps * col, colr, lw=1.4, hw=0.22, hl=0.45, z=8)
        ax.plot(*c, "o", ms=3.5, color=lm.INK, zorder=9)
        ax.set_aspect("equal")
        ax.set_xlim(c[0] - sp, c[0] + sp); ax.set_ylim(c[1] - sp, c[1] + sp)
        ax.set_title(ttl, fontsize=8.2, loc="left", pad=4)
        ax.tick_params(labelsize=7)
        ax.locator_params(nbins=3)
    axes[0].set_xlabel("area of the cell: 1 unit", fontsize=7.5, labelpad=2)
    axes[1].set_xlabel(r"area $\approx 4\times$  ($\det\mathbf{J}_f=4$)", fontsize=7.5, labelpad=2)
    axes[2].set_xlabel(r"area $\approx 36\times$  ($4\times 9$)", fontsize=7.5, labelpad=2)
    # arrows between panels
    for x_fig, lab in [(0.345, r"$\mathbf{J}_f$"), (0.675, r"$\mathbf{J}_g$")]:
        fig.text(x_fig, 0.57, lab, ha="center", fontsize=9, color=lm.INK)
        fig.patches.append(plt.matplotlib.patches.FancyArrowPatch(
            (x_fig - 0.025, 0.5), (x_fig + 0.025, 0.5), transform=fig.transFigure,
            arrowstyle="-|>,head_length=4,head_width=2.5", color=lm.INK, lw=1.0))
    lm.save(fig, __file__, "ch03_composition")


# ----------------------------------------------------------------------
def fig_long_chain():
    d, L, seeds = 64, 60, 12
    fig, ax = lm.figure("text", aspect=0.56)
    colors = {0.8: lm.BLUE, 1.0: lm.GRAY, 1.2: lm.CORAL}
    depth = np.arange(L + 1)
    for s, c in colors.items():
        curves = []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 * seed + int(10 * s))
            u = rng.standard_normal(d); u /= np.linalg.norm(u)
            norms = [1.0]
            for _ in range(L):
                W = rng.standard_normal((d, d)) * s / np.sqrt(d)
                u = u @ W
                norms.append(np.linalg.norm(u))
            curves.append(norms)
            ax.plot(depth, norms, color=c, lw=0.5, alpha=0.35)
        med = np.exp(np.median(np.log(np.array(curves)), axis=0))
        ax.plot(depth, med, color=c, lw=2.0)
    ax.set_yscale("log")
    ax.set_xlim(0, L); ax.set_ylim(1e-7, 1e6)
    ax.set_xlabel("number of layers the signal has passed back through", labelpad=2)
    ax.set_ylabel(r"length of $\mathbf{u}^{\top}\mathbf{J}_L\cdots\mathbf{J}_1$", labelpad=2)
    ax.text(15, 1e4, "scale 1.2: explodes", color=lm.CORAL, fontsize=8, ha="center", va="bottom", rotation=17)
    ax.text(45, 4, "scale 1.0: roughly steady", color="#555a62", fontsize=8, ha="center", va="bottom")
    ax.text(14, 3e-4, "scale 0.8: vanishes", color=lm.BLUE, fontsize=8, ha="center", va="top", rotation=-21)
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6])
    lm.save(fig, __file__, "ch03_long_chain")


if __name__ == "__main__":
    fig_path()
    fig_composition()
    fig_long_chain()
