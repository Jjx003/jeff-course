"""Chapter 2: the gradient field, steepest-ascent paths, the directional-
derivative compass, and why the gradient does not point at the summit."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from ch02_common import lm, TERRAIN, hill, hill_grad, arrow


def fig_field():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.95))
    xs = np.linspace(-3, 3, 241)
    X, Y = np.meshgrid(xs, xs)
    Z = hill(X, Y)
    levels = np.arange(0.25, 3.0, 0.25)
    bounds = np.concatenate([[-0.1], levels, [3.2]])
    norm = BoundaryNorm(bounds, TERRAIN.N)

    def base(ax):
        ax.contourf(X, Y, Z, levels=bounds, cmap=TERRAIN, norm=norm, alpha=0.45)
        ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=0.45, alpha=0.7)
        ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
        ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
        ax.set_xlabel("$x$", labelpad=1)

    # (a) gradient arrows
    ax = fig.add_axes([0.04, 0.12, 0.42, 0.78])
    base(ax); ax.set_ylabel("$y$", labelpad=0)
    g = np.linspace(-2.5, 2.5, 11)
    GX, GY = np.meshgrid(g, g)
    U, V = hill_grad(GX, GY)
    mag = np.hypot(U, V)
    keep = mag > 0.4           # arrows shorter than this would be mere specks
    ax.quiver(GX[keep], GY[keep], U[keep], V[keep], color=lm.INK, angles="xy",
              scale_units="xy", scale=5.0, width=0.0065, headwidth=3.4, headlength=3.8,
              headaxislength=3.4, minlength=0, zorder=4)
    for pk in [(1.0, 0.6), (-1.3, -0.7)]:
        ax.plot(*pk, marker="^", ms=4.5, color=lm.CORAL, zorder=5)
    fig.text(0.02, 0.98, r"(a) the gradient field $\nabla f$", fontsize=8.5, va="top")
    # (b) rain on a two-basin landscape: steepest-descent paths
    ax = fig.add_axes([0.55, 0.12, 0.42, 0.78])
    F = lambda x, y: (x ** 2 - 1) ** 2 + 1.5 * (y - 0.5 * x) ** 2
    dF = lambda x, y: (4 * x * (x ** 2 - 1) - 1.5 * (y - 0.5 * x), 3.0 * (y - 0.5 * x))
    xs2 = np.linspace(-2, 2, 241); ys2 = np.linspace(-2, 2, 241)
    X2, Y2 = np.meshgrid(xs2, ys2)
    Z2 = F(X2, Y2)
    lv = np.array([0.05, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3, 4, 5.5, 7, 9])
    b2 = np.concatenate([[0], lv, [60]])
    ax.contourf(X2, Y2, Z2, levels=b2, cmap=TERRAIN, norm=BoundaryNorm(b2, TERRAIN.N), alpha=0.45)
    ax.contour(X2, Y2, Z2, levels=lv, colors=lm.ACCENT, linewidths=0.45, alpha=0.7)
    starts = [(x, y) for x in np.linspace(-1.85, 1.85, 7) for y in (-1.85, 1.85)]
    starts += [(x, y) for y in np.linspace(-1.2, 1.2, 4) for x in (-1.85, 1.85)]
    starts += [(-0.25, 1.85 - 0.0), (0.25, -1.85), (0.05, 0.9), (-0.05, -0.9)]
    for p0 in starts:
        p = np.array(p0, float); path = [p.copy()]
        for _ in range(6000):
            gx, gy = dF(*p)
            p = p - 0.004 * np.array([gx, gy]); path.append(p.copy())
            if np.hypot(gx, gy) < 1e-3:
                break
        path = np.array(path)
        c = lm.ACCENT if path[-1, 0] > 0 else lm.CORAL
        ax.plot(path[:, 0], path[:, 1], color=c, lw=1.0, zorder=3)
        ax.plot(path[0, 0], path[0, 1], "o", ms=2.4, color=c, zorder=4)
    for q in [(1, 0.5), (-1, -0.5)]:
        ax.plot(*q, marker="o", ms=5, mfc="white", mec=lm.INK, mew=1.0, zorder=5)
    ax.plot(0, 0, marker="x", ms=4.5, color=lm.INK, zorder=5)
    lm.annotate(ax, "pass", xy=(0.05, 0.05), xytext=(0.55, -0.75))
    ax.set_aspect("equal"); ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$x$", labelpad=1)
    fig.text(0.53, 0.98, r"(b) raindrops follow $-\nabla f$ into two lakes", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch02_gradient_field")


def fig_compass():
    """h(x, y) = 10 - x^2 - 2y^2 at P = (1, 1): grad = (-2, -4)."""
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
    P = np.array([1.0, 1.0]); g = np.array([-2.0, -4.0]); gn = np.linalg.norm(g)
    ax = fig.add_axes([0.03, 0.12, 0.40, 0.80])
    xs = np.linspace(-0.4, 2.4, 200)
    X, Y = np.meshgrid(xs, xs)
    H = 10 - X ** 2 - 2 * Y ** 2
    lv = np.arange(2, 10, 0.5)
    ax.contour(X, Y, H, levels=lv, colors=lm.ACCENT, linewidths=0.45, alpha=0.55)
    ax.contour(X, Y, H, levels=[7], colors=lm.ACCENT, linewidths=1.3)
    cmap = lm.cmap("diverging")
    R = 0.75
    for k in range(24):
        th = 2 * np.pi * k / 24
        u = np.array([np.cos(th), np.sin(th)])
        d = g @ u
        arrow(ax, P, P + R * u, cmap(0.5 + 0.5 * d / gn), lw=1.1, hw=0.18, hl=0.36)
    arrow(ax, P, P + 1.12 * R * g / gn, lm.INK, lw=2.2, hw=0.3, hl=0.6, z=7)
    ax.plot(*P, "o", ms=4, color=lm.INK, zorder=8)
    t = np.array([2.0, -1.0]) / np.sqrt(5)
    ax.plot([P[0] - 1.1 * t[0], P[0] + 1.1 * t[0]], [P[1] - 1.1 * t[1], P[1] + 1.1 * t[1]],
            ls=(0, (3, 2)), color=lm.GRAY, lw=0.9, zorder=2)
    wb = dict(fc="white", ec="none", alpha=0.85, pad=1.2)
    ax.text(-0.33, 0.3, "$\\nabla h$: steepest\nuphill direction", color=lm.INK, fontsize=7.5, ha="left", bbox=wb, zorder=9)
    ax.text(-0.33, 1.68, "along the contour:\nno change", color="#666666", fontsize=7.5, ha="left", bbox=wb, zorder=9)
    ax.text(0.80, 1.13, "$P$", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=9)
    ax.text(1.62, 0.02, "contour $h=7$", fontsize=7.5, color=lm.ACCENT, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    ax.set_aspect("equal"); ax.set_xlim(-0.4, 2.4); ax.set_ylim(-0.1, 2.4)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
    fig.text(0.0, 0.98, "(a) 24 directions out of $P$, coloured by slope", fontsize=8.5, va="top")
    # (b) slope vs angle
    ax = fig.add_axes([0.56, 0.17, 0.42, 0.70])
    th = np.linspace(-np.pi, np.pi, 400)
    ax.axhline(0, color="#BBBBBB", lw=0.6)
    ax.scatter(th, gn * np.cos(th), c=cmap(0.5 + 0.5 * np.cos(th)), s=3, lw=0)
    ax.plot([0], [gn], "o", ms=4, color=lm.CORAL)
    ax.plot([np.pi, -np.pi], [-gn, -gn], "o", ms=4, color=lm.BLUE)
    ax.plot([np.pi / 2, -np.pi / 2], [0, 0], "o", ms=4, color=lm.GRAY)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-180^\circ$", r"$-90^\circ$", r"$0^\circ$", r"$90^\circ$", r"$180^\circ$"])
    ax.set_yticks([-gn, 0, gn]); ax.set_yticklabels([r"$-\sqrt{20}$", "0", r"$\sqrt{20}$"])
    ax.set_xlabel(r"angle $\theta$ between $\mathbf{u}$ and $\nabla h$", labelpad=1)
    ax.set_ylabel(r"slope $D_{\mathbf{u}}h$", labelpad=0)
    ax.text(0.15, gn + 0.25, "steepest ascent", color=lm.CORAL, fontsize=7.5)
    ax.text(np.pi - 0.25, -gn - 0.3, "steepest descent", color=lm.BLUE, fontsize=7.5, ha="right", va="center")
    ax.text(np.pi / 2 + 0.12, 0.35, "level", color=lm.GRAY, fontsize=7.5)
    ax.set_ylim(-gn - 0.6, gn + 1.0); ax.set_xlim(-np.pi - 0.2, np.pi + 0.2)
    ax.text(-2.95, 3.4, r"$D_{\mathbf{u}}h=\|\nabla h\|\cos\theta$", fontsize=8.5)
    fig.text(0.52, 0.98, "(b) the slope traces a cosine", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch02_compass")


def fig_not_at_peak():
    """h = 10 - x^2 - 2y^2: gradient vs straight line to the summit; ascent path is y = (y0/x0^2) x^2."""
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.45))
    xs = np.linspace(-3, 3, 300); ys = np.linspace(-2.2, 2.2, 300)
    X, Y = np.meshgrid(xs, ys)
    H = 10 - X ** 2 - 2 * Y ** 2
    ax = fig.add_axes([0.08, 0.13, 0.9, 0.84])
    ax.contourf(X, Y, H, levels=np.arange(-12, 10.5, 1.0), cmap=TERRAIN, alpha=0.4)
    ax.contour(X, Y, H, levels=np.arange(-12, 10, 1.0), colors=lm.ACCENT, linewidths=0.4, alpha=0.6)
    pts = [(2.2, 1.2), (-2.4, 0.9), (-1.6, -1.5), (1.5, -1.6)]
    for (px, py) in pts:
        g = np.array([-2 * px, -4 * py]); g /= np.linalg.norm(g)
        s = -np.array([px, py]); s /= np.linalg.norm(s)
        arrow(ax, (px, py), (px + 0.9 * s[0], py + 0.9 * s[1]), lm.GRAY, lw=1.2, alpha=0.9)
        arrow(ax, (px, py), (px + 0.9 * g[0], py + 0.9 * g[1]), lm.CORAL, lw=1.8)
        ax.plot(px, py, "o", ms=3.5, color=lm.INK, zorder=6)
    # steepest-ascent path from (2.2, 1.2): y = (y0/x0^2) x^2
    x0, y0 = 2.2, 1.2
    xp = np.linspace(x0, 0.0, 200)
    ax.plot(xp, y0 / x0 ** 2 * xp ** 2, color=lm.CORAL, lw=1.0, ls=(0, (4, 2)), zorder=3)
    ax.plot(0, 0, marker="^", ms=6, color=lm.INK, zorder=6)
    ax.text(0.12, -0.3, "summit", fontsize=7.5)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=1.5)
    ax.text(0.25, 1.62, "steepest-ascent path\n(a parabola)", fontsize=7.5, color=lm.CORAL, ha="left", bbox=bb)
    ax.text(-2.9, 1.95, "gradient direction", color=lm.CORAL, fontsize=8, va="top", bbox=bb)
    ax.text(-2.9, 1.58, "straight towards the summit", color="#666666", fontsize=8, va="top", bbox=bb)
    ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
    lm.save(fig, __file__, "ch02_not_at_peak")


if __name__ == "__main__":
    fig_field()
    fig_compass()
    fig_not_at_peak()
