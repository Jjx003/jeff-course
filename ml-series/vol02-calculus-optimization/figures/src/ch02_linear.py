"""Chapter 2: linearisation. Zooming into a contour map; the tangent plane and
how fast its error shrinks; a function with partials but no tangent plane."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ch02_common import lm, TERRAIN, hill, hill_grad, clean3d, arrow


def fig_zoom():
    Q = np.array([0.3, 0.0])
    fQ = hill(*Q); g = np.array(hill_grad(*Q)); gn = np.linalg.norm(g)
    halfw = [2.6, 0.8, 0.25, 0.08]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.95))
    W = 0.235
    for i, hw in enumerate(halfw):
        ax = fig.add_axes([i * 0.255 + 0.01, 0.06, W, W * lm.WIDTHS["wide"] / 1.95 * 0.98])
        xs = np.linspace(Q[0] - hw, Q[0] + hw, 300); ys = np.linspace(Q[1] - hw, Q[1] + hw, 300)
        X, Y = np.meshgrid(xs, ys)
        Z = hill(X, Y)
        if i == 0:
            lv = np.arange(0.25, 3.0, 0.25)
        else:
            step = gn * hw / 4.5
            lv = fQ + step * np.arange(-12, 13)
        lvf = np.concatenate([[min(Z.min(), lv[0]) - 1], lv, [max(Z.max(), lv[-1]) + 1]])
        ax.contourf(X, Y, Z, levels=lvf, cmap=TERRAIN, alpha=0.45, vmin=-0.5, vmax=3.2)
        ax.contour(X, Y, Z, levels=lv, colors=lm.ACCENT, linewidths=0.55)
        ax.plot(*Q, "o", ms=3, color=lm.INK, zorder=5)
        if i < 3:
            nw = halfw[i + 1]
            ax.add_patch(Rectangle(Q - nw, 2 * nw, 2 * nw, fill=False, ec=lm.CORAL, lw=1.0, zorder=6))
        if i == 3:
            arrow(ax, Q, Q + 0.55 * hw * g / gn, lm.CORAL, lw=1.6, z=7)
            ax.text(Q[0] + 0.62 * hw * g[0] / gn, Q[1] + 0.55 * hw * g[1] / gn - 0.30 * hw,
                    r"$\nabla f$", color=lm.CORAL, fontsize=9, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8), zorder=8)
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(lm.CORAL if i > 0 else "#BBBBBB"); s.set_linewidth(0.8)
        lab = ["whole hill", r"zoom $\times 3$", r"zoom $\times 10$", r"zoom $\times 30$"][i]
        fig.text(i * 0.255 + 0.01 + W / 2, 0.99, lab, ha="center", va="top", fontsize=8.5)
    lm.save(fig, __file__, "ch02_zoom")


def fig_tangent_plane():
    x0, y0 = 1.6, 0.0
    z0 = hill(x0, y0); gx, gy = hill_grad(x0, y0)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
    ax = fig.add_axes([-0.04, -0.06, 0.55, 1.08], projection="3d", computed_zorder=False)
    xs = np.linspace(-0.5, 3.2, 90); ys = np.linspace(-2.0, 2.2, 90)
    X, Y = np.meshgrid(xs, ys)
    ax.plot_surface(X, Y, hill(X, Y), cmap=TERRAIN, rstride=2, cstride=2, lw=0.1,
                    edgecolor=(1, 1, 1, 0.2), alpha=0.7, vmin=-0.6, vmax=3.2, zorder=1)
    s = np.linspace(-0.5, 0.5, 9)
    PX, PY = np.meshgrid(x0 + s, y0 + s)
    PZ = z0 + gx * (PX - x0) + gy * (PY - y0)
    ax.plot_surface(PX, PY, PZ, color=lm.GOLD, alpha=0.5, lw=0.3, edgecolor=(1, 1, 1, 0.5), zorder=3)
    t = np.linspace(-0.5, 0.5, 2)
    ax.plot(x0 + t, np.full_like(t, y0), z0 + gx * t, color=lm.CORAL, lw=1.4, zorder=4)
    ax.plot(np.full_like(t, x0), y0 + t, z0 + gy * t, color=lm.BLUE, lw=1.4, zorder=4)
    ax.scatter([x0], [y0], [z0], s=24, color=lm.INK, edgecolor="white", linewidth=0.6, depthshade=False, zorder=5)
    clean3d(ax)
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([-2, 0, 2]); ax.set_zticks([0, 1, 2, 3])
    ax.set_xlabel("$x$", fontsize=8, labelpad=-8); ax.set_ylabel("$y$", fontsize=8, labelpad=-8)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_zlim(0, 3.1)
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((xs[-1] - xs[0], ys[-1] - ys[0], 2.6), zoom=1.05)
    fig.text(0.0, 0.97, "(a) the tangent plane at $P$", fontsize=8.5, va="top")
    # (b) error vs step length
    ax = fig.add_axes([0.62, 0.17, 0.36, 0.70])
    hs = np.geomspace(1e-3, 1.0, 60)
    rng = np.random.default_rng(0)
    for k, th in enumerate(rng.uniform(0, 2 * np.pi, 5)):
        u = np.array([np.cos(th), np.sin(th)])
        err = [abs(hill(x0 + h * u[0], y0 + h * u[1]) - (z0 + h * (gx * u[0] + gy * u[1]))) for h in hs]
        ax.loglog(hs, err, color=lm.ACCENT, lw=1.0, alpha=0.75)
    # a wrong plane: slopes off by 0.3
    u = np.array([np.cos(0.4), np.sin(0.4)])
    errw = [abs(hill(x0 + h * u[0], y0 + h * u[1]) - (z0 + h * ((gx + 0.3) * u[0] + gy * u[1]))) for h in hs]
    ax.loglog(hs, errw, color=lm.GRAY, lw=1.2, ls=(0, (4, 2)))
    ax.text(1.2e-3, 2.5e-2, "a wrong plane:\nerror $\\propto \\|\\mathbf{h}\\|$", color="#666666", fontsize=7.5)
    ax.text(1.4e-2, 2e-7, "tangent plane,\nfive directions:\nerror $\\propto \\|\\mathbf{h}\\|^2$", color=lm.ACCENT, fontsize=7.5)
    ax.set_xlabel(r"step length $\|\mathbf{h}\|$", labelpad=1)
    ax.set_ylabel("error of the plane", labelpad=1)
    ax.set_ylim(1e-7, 2)
    fig.text(0.56, 0.97, "(b) how fast the error vanishes", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch02_tangent_plane")


def fig_nondiff():
    """f(x,y) = xy/(x^2+y^2), f(0,0)=0: constant along every ray from the origin."""
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], lm.WIDTHS["margin"]))
    xs = np.linspace(-1, 1, 401)
    X, Y = np.meshgrid(xs, xs)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = X * Y / (X ** 2 + Y ** 2)
    ax.imshow(Z, extent=(-1, 1, -1, 1), origin="lower", cmap=lm.cmap("diverging"), vmin=-0.55, vmax=0.55)
    ax.contour(X, Y, Z, levels=np.linspace(-0.45, 0.45, 7), colors="white", linewidths=0.5, alpha=0.8)
    ax.axhline(0, color=lm.INK, lw=1.3); ax.axvline(0, color=lm.INK, lw=1.3)
    ax.text(0.5, 0.5, r"$+\frac{1}{2}$", ha="center", va="center", fontsize=9)
    ax.text(-0.5, -0.5, r"$+\frac{1}{2}$", ha="center", va="center", fontsize=9)
    ax.text(-0.5, 0.5, r"$-\frac{1}{2}$", ha="center", va="center", fontsize=9)
    ax.text(0.5, -0.5, r"$-\frac{1}{2}$", ha="center", va="center", fontsize=9)
    ax.text(0.97, 0.06, "$0$ on axes", ha="right", va="bottom", fontsize=7.5,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.5)
    lm.save(fig, __file__, "ch02_nondiff")


if __name__ == "__main__":
    fig_zoom()
    fig_tangent_plane()
    fig_nondiff()
