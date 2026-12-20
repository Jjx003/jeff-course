"""Chapter 2: a surface and its contour map; a gallery of four surfaces."""
import numpy as np
import matplotlib.pyplot as plt
from ch02_common import lm, TERRAIN, hill, clean3d


def fig_surface_contour():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    xs = np.linspace(-3, 3, 161)
    X, Y = np.meshgrid(xs, xs)
    Z = hill(X, Y)
    levels = np.arange(0.25, 3.0, 0.25)
    # (a) surface
    ax = fig.add_axes([-0.04, -0.06, 0.56, 1.06], projection="3d")
    from matplotlib.colors import BoundaryNorm
    bounds = np.concatenate([[-0.1], levels, [3.2]])
    norm = BoundaryNorm(bounds, TERRAIN.N)
    ax.plot_surface(X, Y, Z, cmap=TERRAIN, norm=norm, rstride=1, cstride=1, lw=0,
                    antialiased=False, shade=True)
    ax.set_zlim(0, 3.2)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    clean3d(ax)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2]); ax.set_zticks([0, 1, 2, 3])
    ax.set_xlabel("$x$", fontsize=8, labelpad=-8); ax.set_ylabel("$y$", fontsize=8, labelpad=-8)
    ax.text(3.0, 3.4, 3.5, "height", fontsize=7.5, color="#555555")
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((1, 1, 0.62), zoom=1.05)
    fig.text(0.02, 0.96, "(a) the surface $z=f(x,y)$", fontsize=8.5, va="top")
    # (b) contour map
    ax = fig.add_axes([0.58, 0.12, 0.40, 0.76])
    ax.contourf(X, Y, Z, levels=bounds, cmap=TERRAIN, norm=norm, alpha=0.75)
    cs = ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=0.6)
    ax.clabel(cs, levels=[0.5, 1.5], fontsize=7, fmt="%.1f", inline_spacing=2)
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
    ax.plot([1.0], [0.6], marker="^", ms=5, color=lm.INK)
    ax.plot([-1.3], [-0.7], marker="^", ms=4, color=lm.INK)
    lm.annotate(ax, "summit, 3.0", xy=(1.05, 0.7), xytext=(0.9, 2.3))
    lm.annotate(ax, "lines crowd:\nsteep", xy=(-1.95, -0.25), xytext=(-2.85, 1.25))
    lm.annotate(ax, "no lines:\nflat plain", xy=(2.35, -1.6), xytext=(0.9, -2.75))
    ax.plot([-0.29], [-0.13], marker="o", ms=3, color=lm.INK)
    lm.annotate(ax, "pass", xy=(-0.2, -0.05), xytext=(-0.9, 2.2))
    fig.text(0.58, 0.96, "(b) the same hill as a contour map", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch02_surface_contour")


def fig_gallery():
    fs = [
        ("(a) bowl", lambda x, y: x ** 2 + y ** 2, "$x^2+y^2$"),
        ("(b) saddle", lambda x, y: x ** 2 - y ** 2, "$x^2-y^2$"),
        ("(c) long valley", lambda x, y: 0.15 * x ** 2 + 2 * y ** 2, r"$0.15x^2+2y^2$"),
        ("(d) tilted plane", lambda x, y: 0.8 * x + 0.4 * y, r"$0.8x+0.4y$"),
    ]
    LEVELS = [np.linspace(0.3, 7.5, 11),
              np.linspace(-3.6, 3.6, 13),
              np.array([0.04, 0.12, 0.25, 0.42, 0.62, 0.9, 1.3, 1.9, 2.7, 3.8, 5.2, 7.0]),
              None]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.35))
    xs = np.linspace(-2, 2, 81)
    X, Y = np.meshgrid(xs, xs)
    w = 0.25
    for i, (title, f, formula) in enumerate(fs):
        Z = f(X, Y)
        ax = fig.add_axes([i * w - 0.015, 0.47, w + 0.03, 0.48], projection="3d")
        ax.plot_surface(X, Y, Z, cmap=TERRAIN, rstride=3, cstride=3, lw=0.15,
                        edgecolor=(1, 1, 1, 0.3), vmin=Z.min() - 0.3 * np.ptp(Z), vmax=Z.max())
        clean3d(ax)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=26, azim=-60)
        ax.set_box_aspect((1, 1, 0.75), zoom=1.0)
        fig.text(i * w + 0.02, 0.99, title, fontsize=8.5, va="top")
        ax2 = fig.add_axes([i * w + 0.035, 0.08, w - 0.06, 0.36])
        # explicit levels so that each shape's contours show clearly (closed
        # ellipses for the valley, an X through the saddle point)
        lv = LEVELS[i] if LEVELS[i] is not None else 11
        ax2.contour(X, Y, Z, levels=lv, cmap=TERRAIN, linewidths=0.8,
                    vmin=Z.min() - 0.4 * np.ptp(Z), vmax=Z.max())
        ax2.set_aspect("equal")
        ax2.set_xticks([]); ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.5)
        ax2.text(0.5, -0.1, formula, transform=ax2.transAxes, ha="center", va="top", fontsize=8)
    lm.save(fig, __file__, "ch02_gallery")


if __name__ == "__main__":
    fig_surface_contour()
    fig_gallery()
