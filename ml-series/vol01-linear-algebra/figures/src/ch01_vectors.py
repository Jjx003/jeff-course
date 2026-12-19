"""Chapter 1: a vector as a point and as an arrow (2-D and 3-D), and the
three basic operations (addition, scaling, subtraction) drawn as arrows."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")


def arrow(ax, start, end, color, lw=2.0, ls="-", alpha=1.0, z=3):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28",
                                color=color, lw=lw, ls=ls, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def plane(ax, lo, hi, ticks=True):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    for s in ["left", "bottom"]:
        ax.spines[s].set_position("zero")
        ax.spines[s].set_color("#999999")
    ax.tick_params(length=2.5, labelsize=7.5)
    ax.set_xticks([t for t in range(int(np.ceil(lo[0])), int(hi[0]) + 1) if t != 0])
    ax.set_yticks([t for t in range(int(np.ceil(lo[1])), int(hi[1]) + 1) if t != 0])
    ax.grid(True, color="#EEEEEE", lw=0.5, zorder=0)


def fig_point_arrow():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
    # (a) point
    ax = fig.add_axes([0.0, 0.02, 0.27, 0.84])
    plane(ax, (-0.6, -0.6), (4.2, 3.2))
    ax.plot([3, 3], [0, 2], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.plot([0, 3], [2, 2], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.scatter([3], [2], s=34, color=lm.ACCENT, zorder=5)
    ax.text(3.15, 2.25, r"$(3,\,2)$", fontsize=8.5, color=lm.ACCENT)
    ax.text(1.5, 2.1, r"$x_1=3$ along", fontsize=7.5, ha="center", va="bottom", color=lm.GRAY)
    ax.text(3.1, 1.0, r"$x_2=2$" "\nup", fontsize=7.5, ha="left", va="center", color=lm.GRAY)
    fig.text(0.0, 0.97, "(a) a point: a location", fontsize=8.5, va="top")
    # (b) arrow
    ax = fig.add_axes([0.33, 0.02, 0.27, 0.84])
    plane(ax, (-0.6, -0.6), (4.2, 3.2))
    arrow(ax, (0, 0), (3, 2), lm.ACCENT)
    arrow(ax, (0.6, 0.9), (3.6, 2.9), lm.ACCENT, lw=1.2, alpha=0.35)
    arrow(ax, (1.0, -0.4), (4.0, 1.6), lm.ACCENT, lw=1.2, alpha=0.35)
    ax.text(1.3, 1.25, r"$\mathbf{x}$", fontsize=10, color=lm.ACCENT, ha="right")
    lm.annotate(ax, "same arrow,\nmoved", xy=(2.6, 2.45), xytext=(0.2, 2.75), color=lm.GRAY)
    fig.text(0.33, 0.97, "(b) an arrow: a displacement", fontsize=8.5, va="top")
    # (c) 3-D
    ax = fig.add_axes([0.64, -0.06, 0.36, 1.0], projection="3d")
    p = np.array([2, 3, 6])
    ax.plot([0, 2.6], [0, 0], [0, 0], color="#999999", lw=0.8)
    ax.plot([0, 0], [0, 3.8], [0, 0], color="#999999", lw=0.8)
    ax.plot([0, 0], [0, 0], [0, 6.8], color="#999999", lw=0.8)
    ax.text(2.8, 0, 0, r"$x_1$", fontsize=8); ax.text(0, 4.0, 0, r"$x_2$", fontsize=8)
    ax.text(0, 0, 7.0, r"$x_3$", fontsize=8)
    dash = dict(color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.plot([2, 2], [0, 3], [0, 0], **dash); ax.plot([0, 2], [3, 3], [0, 0], **dash)
    ax.plot([2, 2], [3, 3], [0, 6], **dash)
    ax.scatter([2], [3], [0], s=8, color=lm.GRAY)
    ax.quiver(0, 0, 0, *p, color=lm.ACCENT, lw=2.0, arrow_length_ratio=0.12)
    ax.scatter(*p, s=26, color=lm.ACCENT, depthshade=False)
    ax.text(2.1, 3.1, 6.3, r"$(2,\,3,\,6)$", fontsize=8.5, color=lm.ACCENT)
    ax.set_xlim(0, 3); ax.set_ylim(0, 4); ax.set_zlim(0, 7)
    ax.set_box_aspect((3, 4, 7), zoom=0.95)
    ax.view_init(elev=18, azim=-52)
    ax.set_axis_off()
    fig.text(0.66, 0.97, "(c) the same idea in three dimensions", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch01_point_arrow")


def fig_vector_ops():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
    u, v = np.array([3, 1]), np.array([1, 2])
    # (a) addition
    ax = fig.add_axes([0.0, 0.06, 0.31, 0.84])
    plane(ax, (-0.5, -0.5), (4.6, 3.6))
    ax.fill([0, 3, 4, 1], [0, 1, 3, 2], color=lm.ACCENT, alpha=0.06, lw=0)
    arrow(ax, (0, 0), u, lm.CORAL); arrow(ax, (0, 0), v, lm.GREEN)
    arrow(ax, u, u + v, lm.GREEN, lw=1.3, ls=(0, (3, 2)), alpha=0.8)
    arrow(ax, v, u + v, lm.CORAL, lw=1.3, ls=(0, (3, 2)), alpha=0.8)
    arrow(ax, (0, 0), u + v, lm.ACCENT, lw=2.2)
    ax.text(1.7, 0.25, r"$\mathbf{u}$", color=lm.CORAL, fontsize=9.5)
    ax.text(0.2, 1.15, r"$\mathbf{v}$", color=lm.GREEN, fontsize=9.5)
    ax.text(1.95, 1.72, r"$\mathbf{u}+\mathbf{v}$", color=lm.ACCENT, fontsize=9.5, ha="right")
    fig.text(0.0, 0.99, "(a) add: tip to tail", fontsize=8.5, va="top")
    # (b) scaling
    ax = fig.add_axes([0.345, 0.06, 0.31, 0.84])
    plane(ax, (-2.6, -1.6), (4.6, 2.6))
    w = np.array([2, 1])
    arrow(ax, (0, 0), 2 * w, lm.PURPLE, lw=1.5, alpha=0.55)
    arrow(ax, (0, 0), -w, lm.CORAL, lw=1.8)
    arrow(ax, (0, 0), w, lm.ACCENT, lw=2.2)
    arrow(ax, (0, 0), 0.5 * w, lm.GOLD, lw=2.6)
    ax.text(4.0, 2.15, r"$2\mathbf{w}$", color=lm.PURPLE, fontsize=9.5, ha="center")
    ax.text(1.95, 1.25, r"$\mathbf{w}$", color=lm.ACCENT, fontsize=9.5, ha="center")
    ax.text(0.45, 0.62, r"$\frac{1}{2}\mathbf{w}$", color=lm.WARN, fontsize=9, ha="center", va="bottom")
    ax.text(-1.5, -0.25, r"$-\mathbf{w}$", color=lm.CORAL, fontsize=9.5, ha="center")
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=0)
    fig.text(0.345, 0.99, "(b) scale: stretch, shrink, flip", fontsize=8.5, va="top")
    # (c) subtraction
    ax = fig.add_axes([0.69, 0.06, 0.31, 0.84])
    plane(ax, (-0.5, -0.5), (4.6, 3.6))
    a, b = u + v, v
    arrow(ax, (0, 0), a, lm.ACCENT, lw=1.6, alpha=0.6)
    arrow(ax, (0, 0), b, lm.GREEN, lw=1.6, alpha=0.6)
    arrow(ax, b, a, lm.CORAL, lw=2.4)
    ax.scatter(*a, s=14, color=lm.ACCENT, zorder=6); ax.scatter(*b, s=14, color=lm.GREEN, zorder=6)
    ax.text(4.08, 3.1, r"$\mathbf{a}$", color=lm.ACCENT, fontsize=9.5)
    ax.text(0.65, 2.1, r"$\mathbf{b}$", color=lm.GREEN, fontsize=9.5, ha="right")
    ax.text(2.55, 2.95, r"$\mathbf{a}-\mathbf{b}$", color=lm.CORAL, fontsize=9.5, ha="center")
    fig.text(0.69, 0.99, r"(c) subtract: the step from $\mathbf{b}$ to $\mathbf{a}$", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch01_vector_ops")


if __name__ == "__main__":
    fig_point_arrow()
    fig_vector_ops()
