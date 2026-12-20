"""Chapter 3: matrices as machines that warp the plane.

Produces
  ch03_linear_vs_not.pdf  linear map vs. translation vs. bending
  ch03_basis_land.pdf     columns = where e1, e2 land; Ax = x1 Ae1 + x2 Ae2
  ch03_gallery.pdf        scale, rotate, shear, reflect, project, stretch
  ch03_projection.pdf     projection onto a line, one vector and a cloud
  ch03_composition.pdf    shear-then-rotate vs rotate-then-shear
Everything is computed from the stated matrices.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

lm.setup(accent="1A5276")

FAINT = "#D5D9DE"

# The letter F as a polygon: asymmetric, so reflections and rotations show.
F_SHAPE = 0.75 * np.array([[0.25, 0.2], [0.55, 0.2], [0.55, 0.8], [1.05, 0.8],
                          [1.05, 1.08], [0.55, 1.08], [0.55, 1.42], [1.2, 1.42],
                          [1.2, 1.7], [0.25, 1.7]])
LBL = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6)


def arrow(ax, start, end, color, lw=2.0, ls="-", alpha=1.0, z=6, hw=0.28, hl=0.55):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, ls=ls, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def grid_lines(n=4, lo=None, hi=None, samples=60):
    """Return a list of (k x 2) arrays: vertical and horizontal grid lines."""
    lo = -n if lo is None else lo
    hi = n if hi is None else hi
    t = np.linspace(lo, hi, samples)
    lines = []
    for k in range(lo, hi + 1):
        lines.append(("v", k, np.column_stack([np.full_like(t, k), t])))
        lines.append(("h", k, np.column_stack([t, np.full_like(t, k)])))
    return lines


def draw_grid(ax, f, n=4, color=None, lw=0.7, alpha=1.0, axes_color=None, z=2):
    color = color or lm.ACCENT
    for kind, k, pts in grid_lines(n):
        q = f(pts)
        is_axis = (k == 0)
        ax.plot(q[:, 0], q[:, 1], color=(axes_color or color) if is_axis else color,
                lw=lw * (1.8 if is_axis else 1.0), alpha=alpha, zorder=z,
                solid_capstyle="butt")


def draw_faint_grid(ax, n=4):
    for kind, k, pts in grid_lines(n, samples=2):
        ax.plot(pts[:, 0], pts[:, 1], color=FAINT, lw=0.5 if k else 0.9, zorder=1)


def frame(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_axis_off()


def linmap(M):
    M = np.asarray(M, float)
    return lambda P: P @ M.T


def draw_matrix(ax, x, y, M, fs=8, colw=0.34, rowh=0.17, color=None, fmt=None, pad=0.06):
    """Write a 2x2 (or 2xk) matrix with square brackets in axes coords."""
    color = color or lm.INK
    M = np.asarray(M)
    r, c = M.shape
    fmt = fmt or (lambda v: f"{v:g}")
    for i in range(r):
        for j in range(c):
            ax.text(x + (j - (c - 1) / 2) * colw, y - (i - (r - 1) / 2) * rowh, fmt(M[i, j]),
                    transform=ax.transAxes, ha="center", va="center", fontsize=fs, color=color)
    half_w = (c - 1) * colw / 2 + pad
    half_h = r * rowh / 2 + 0.005
    tick = 0.025
    for s in (-1, 1):
        xs = x + s * half_w
        ax.plot([xs - s * tick, xs, xs, xs - s * tick],
                [y + half_h, y + half_h, y - half_h, y - half_h],
                transform=ax.transAxes, color=color, lw=0.7, clip_on=False)


# ---------------------------------------------------------------------------
def fig_linear_vs_not():
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.45))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.08)
    n, lim = 3, 3.4
    A = np.array([[1.0, 0.55], [0.25, 0.85]])
    shift = np.array([0.9, 0.6])

    def bend(P):
        x, y = P[:, 0], P[:, 1]
        return np.column_stack([x + 0.12 * y ** 2, y + 0.28 * np.sin(1.1 * x)])

    maps = [linmap(A), lambda P: P + shift, bend]
    titles = ["(a) linear: lines stay straight,\nparallel, evenly spaced",
              "(b) shift every point: the\norigin moves, so not linear",
              "(c) bend: grid lines curve,\nso not linear"]
    for ax, f, title in zip(axes, maps, titles):
        draw_faint_grid(ax, n)
        draw_grid(ax, f, n=n, lw=0.75, axes_color=lm.ACCENT)
        o = f(np.array([[0.0, 0.0]]))[0]
        ax.scatter([0], [0], s=16, color=lm.GRAY, zorder=7)
        moved = np.linalg.norm(o) > 1e-9
        ax.scatter([o[0]], [o[1]], s=26, color=lm.CORAL if moved else lm.ACCENT, zorder=8,
                   edgecolor="white", lw=0.6)
        if moved:
            arrow(ax, (0, 0), o, lm.CORAL, lw=1.2, hw=0.2, hl=0.4)
        frame(ax, lim)
        ax.set_title(title, fontsize=8.3, loc="left", pad=3)
    lm.annotate(axes[0], "origin stays put", xy=(0.05, -0.1), xytext=(0.6, -2.9),
                color=lm.ACCENT)
    lm.annotate(axes[1], "origin lands here", xy=(0.95, 0.7), xytext=(0.9, -2.9),
                color=lm.CORAL)
    lm.save(fig, __file__, "ch03_linear_vs_not")


# ---------------------------------------------------------------------------
def fig_basis_land():
    A = np.array([[2.0, -1.0], [1.0, 1.0]])
    x = np.array([2.0, 1.0])
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.95))
    axL = fig.add_axes([0.0, 0.0, 0.42, 0.9])
    axR = fig.add_axes([0.53, 0.0, 0.47, 0.9])

    # left: the standard grid
    lim = (-1.6, 3.6, -1.3, 3.8)
    draw_faint_grid(axL, 4)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    axL.add_patch(Polygon(sq, closed=True, color=lm.GOLD, alpha=0.25, lw=0, zorder=2))
    arrow(axL, (0, 0), (1, 0), lm.CORAL, lw=2.2)
    arrow(axL, (0, 0), (0, 1), lm.GREEN, lw=2.2)
    arrow(axL, (1, 0), (2, 0), lm.CORAL, lw=1.3, ls=(0, (3, 2)), alpha=0.75)
    arrow(axL, (2, 0), (2, 1), lm.GREEN, lw=1.3, ls=(0, (3, 2)), alpha=0.75)
    arrow(axL, (0, 0), x, lm.ACCENT, lw=2.4, z=7)
    axL.text(0.5, -0.33, r"$\mathbf{e}_1$", color=lm.CORAL, fontsize=10, ha="center")
    axL.text(-0.32, 0.5, r"$\mathbf{e}_2$", color=lm.GREEN, fontsize=10, ha="center")
    axL.text(2.1, 1.12, r"$\mathbf{x}=2\mathbf{e}_1+1\mathbf{e}_2$", color=lm.ACCENT,
             fontsize=9.5, ha="left", bbox=LBL)
    axL.text(-1.5, 3.5, r"input space: $\mathbf{x}=(2,\,1)^{\mathsf{T}}$",
             fontsize=8.5, color=lm.INK, bbox=LBL)
    axL.set_xlim(lim[0], lim[1]); axL.set_ylim(lim[2], lim[3])
    axL.set_aspect("equal"); axL.set_axis_off()

    # right: the warped grid
    f = linmap(A)
    draw_grid(axR, f, n=4, color="#9DB4C8", lw=0.55, axes_color="#7F9AB1", z=1)
    axR.add_patch(Polygon(f(sq), closed=True, color=lm.GOLD, alpha=0.25, lw=0, zorder=2))
    a1, a2 = A[:, 0], A[:, 1]
    arrow(axR, (0, 0), a1, lm.CORAL, lw=2.2)
    arrow(axR, (0, 0), a2, lm.GREEN, lw=2.2)
    arrow(axR, a1, 2 * a1, lm.CORAL, lw=1.3, ls=(0, (3, 2)), alpha=0.75)
    arrow(axR, 2 * a1, 2 * a1 + a2, lm.GREEN, lw=1.3, ls=(0, (3, 2)), alpha=0.75)
    arrow(axR, (0, 0), A @ x, lm.ACCENT, lw=2.4, z=7)
    axR.text(1.25, 0.25, r"$\mathbf{A}\mathbf{e}_1=(2,1)^{\mathsf{T}}$", color=lm.CORAL,
             fontsize=8.5, ha="left", va="top", bbox=LBL)
    axR.text(-1.15, 1.25, r"$\mathbf{A}\mathbf{e}_2=(-1,1)^{\mathsf{T}}$", color=lm.GREEN,
             fontsize=8.5, ha="center", va="bottom", bbox=LBL)
    axR.text(3.1, 3.15, r"$\mathbf{A}\mathbf{x}=2\mathbf{A}\mathbf{e}_1+1\mathbf{A}\mathbf{e}_2=(3,3)^{\mathsf{T}}$",
             color=lm.ACCENT, fontsize=9, ha="right", va="bottom", bbox=LBL)
    axR.text(-2.2, 4.25, "output space: the same grid, carried along",
             fontsize=8.5, color=lm.INK, bbox=LBL)
    axR.set_xlim(-2.3, 4.6); axR.set_ylim(-1.3, 4.5)
    axR.set_aspect("equal"); axR.set_axis_off()

    # machine arrow between the panels
    fig.patches.append(plt.matplotlib.patches.FancyArrowPatch(
        (0.405, 0.46), (0.535, 0.46), transform=fig.transFigure,
        arrowstyle="-|>,head_length=6,head_width=3.5", lw=1.4, color=lm.INK))
    fig.text(0.47, 0.5, r"$\mathbf{A}$", fontsize=12, ha="center", va="bottom")
    lm.save(fig, __file__, "ch03_basis_land")


# ---------------------------------------------------------------------------
def fig_gallery():
    th = np.deg2rad(30)
    u = np.array([np.cos(th), np.sin(th)])
    mats = [
        ("(a) scale", np.array([[1.5, 0], [0, 0.6]]), None),
        ("(b) rotate by 30°", np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]),
         [["cos 30°", "−sin 30°"], ["sin 30°", "cos 30°"]]),
        ("(c) shear", np.array([[1, 0.8], [0, 1]]), None),
        ("(d) reflect in the line $x_2 = x_1$", np.array([[0, 1], [1, 0]]), None),
        ("(e) project onto a line", np.outer(u, u), [["0.75", "0.43"], ["0.43", "0.25"]]),
        ("(f) stretch one diagonal, squash the other", np.array([[1.25, 0.75], [0.75, 1.25]]), None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 5.0))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.96, wspace=0.08, hspace=0.42)
    lim = 2.3
    for ax, (title, M, labels) in zip(axes.flat, mats):
        f = linmap(M)
        draw_faint_grid(ax, 3)
        ax.add_patch(Polygon(F_SHAPE, closed=True, fc="none", ec="#B9BEC5", lw=0.8,
                             ls=(0, (2, 1.5)), zorder=2))
        draw_grid(ax, f, n=5, color="#9DB4C8", lw=0.55, axes_color="#7F9AB1", z=2)
        ax.add_patch(Polygon(f(F_SHAPE), closed=True, fc=lm.GOLD, ec="#A97A10", alpha=0.9,
                             lw=0.8, zorder=4))
        if title.startswith("(d)"):
            ax.plot([-3, 3], [-3, 3], color=lm.PURPLE, lw=0.9, ls=(0, (4, 2)), zorder=3)
        arrow(ax, (0, 0), M[:, 0], lm.CORAL, lw=1.9, hw=0.22, hl=0.45)
        arrow(ax, (0, 0), M[:, 1], lm.GREEN, lw=1.9, hw=0.22, hl=0.45)
        if title.startswith("(e)"):
            t = np.linspace(-3, 3, 2)
            ax.plot(t * u[0], t * u[1], color=lm.PURPLE, lw=0.9, ls=(0, (4, 2)), zorder=3)
        frame(ax, lim)
        ax.set_title(title, fontsize=8.5, loc="left", pad=2)
        if labels is None:
            draw_matrix(ax, 0.5, -0.1, M, fs=8, colw=0.16, rowh=0.075,
                        pad=0.09 if np.any(M != np.round(M)) and max(len(f"{v:g}") for v in M.flat) > 3 else 0.07)
        else:
            wide_ = "sin" in labels[0][1]
            draw_matrix(ax, 0.5, -0.1, np.array(labels, dtype=object), fs=7.5,
                        colw=0.27 if wide_ else 0.15, rowh=0.075,
                        fmt=lambda v: v, pad=0.13 if wide_ else 0.08)
    lm.save(fig, __file__, "ch03_gallery")


# ---------------------------------------------------------------------------
def fig_projection():
    u = np.array([4.0, 3.0]) / 5.0
    P = np.outer(u, u)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.9, wspace=0.08)

    # (a) one vector
    x = np.array([1.0, 2.0])
    px = P @ x
    t = np.linspace(-0.8, 3.2, 2)
    for ax in (axL, axR):
        draw_faint_grid(ax, 4)
        ax.plot(t * u[0] * 1.0, t * u[1] * 1.0, color=lm.PURPLE, lw=1.0, zorder=2)
    axL.plot([x[0], px[0]], [x[1], px[1]], color=lm.GRAY, lw=1.0, ls=(0, (3, 2)), zorder=3)
    # right-angle mark at px
    d1 = u * 0.17
    d2 = (x - px) / np.linalg.norm(x - px) * 0.17
    sq = np.array([px + d1, px + d1 + d2, px + d2])
    axL.plot(sq[:, 0], sq[:, 1], color=lm.GRAY, lw=0.7, zorder=3)
    arrow(axL, (0, 0), u, lm.PURPLE, lw=2.0)
    arrow(axL, (0, 0), x, lm.ACCENT, lw=2.2)
    arrow(axL, (0, 0), px, lm.CORAL, lw=2.2, z=7)
    axL.text(0.42, 0.05, r"$\mathbf{u}$", color=lm.PURPLE, fontsize=10)
    axL.text(0.85, 2.08, r"$\mathbf{x}=(1,2)^{\mathsf{T}}$", color=lm.ACCENT, fontsize=9,
             ha="right")
    axL.text(1.75, 1.0, r"$\mathbf{P}\mathbf{x}=(\mathbf{u}\cdot\mathbf{x})\,\mathbf{u}$"
             "\n" r"$=(1.6,\,1.2)^{\mathsf{T}}$", color=lm.CORAL, fontsize=9, va="top")
    lm.annotate(axL, r"$\mathbf{x}-\mathbf{P}\mathbf{x}\perp\mathbf{u}$",
                xy=(1.3, 1.6), xytext=(1.7, 2.35), color=lm.GRAY)
    axL.set_xlim(-0.8, 3.0); axL.set_ylim(-0.6, 2.6)
    axL.set_aspect("equal"); axL.set_axis_off()
    axL.set_title("(a) one vector and its shadow", fontsize=8.5, loc="left", pad=2)

    # (b) a cloud
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(40, 2)) @ np.array([[0.7, 0.0], [0.15, 0.55]]) + np.array([1.0, 1.0])
    proj = pts @ P.T
    for p, q in zip(pts, proj):
        axR.plot([p[0], q[0]], [p[1], q[1]], color=lm.GRAY, lw=0.45, alpha=0.7, zorder=3)
    axR.scatter(pts[:, 0], pts[:, 1], s=11, color=lm.ACCENT, zorder=5, edgecolor="white", lw=0.3)
    axR.scatter(proj[:, 0], proj[:, 1], s=11, color=lm.CORAL, zorder=6, edgecolor="white", lw=0.3)
    axR.text(2.9, 0.15, "every point drops\nstraight onto the line", fontsize=8, color=lm.INK,
             ha="center")
    axR.set_xlim(-0.8, 3.6); axR.set_ylim(-0.6, 2.6)
    axR.set_aspect("equal"); axR.set_axis_off()
    axR.set_title("(b) the whole plane flattened onto the line", fontsize=8.5, loc="left", pad=2)
    lm.save(fig, __file__, "ch03_projection")


# ---------------------------------------------------------------------------
def fig_composition():
    th = np.deg2rad(90)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).round(12)
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    rows = [("shear first, then rotate:", [("start", np.eye(2)), ("after shear S", S),
                                          ("after rotation R:  RS", R @ S)]),
            ("rotate first, then shear:", [("start", np.eye(2)), ("after rotation R", R),
                                          ("after shear S:  SR", S @ R)])]
    fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 4.3))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.28, hspace=0.3)
    lim = 2.3
    for r, (rowtitle, steps) in enumerate(rows):
        for c, (label, M) in enumerate(steps):
            ax = axes[r, c]
            f = linmap(M)
            draw_faint_grid(ax, 3)
            draw_grid(ax, f, n=5, color="#9DB4C8", lw=0.55, axes_color="#7F9AB1", z=2)
            ax.add_patch(Polygon(f(F_SHAPE), closed=True, fc=lm.GOLD, ec="#A97A10",
                                 alpha=0.9, lw=0.8, zorder=4))
            arrow(ax, (0, 0), M[:, 0], lm.CORAL, lw=1.8, hw=0.22, hl=0.45)
            arrow(ax, (0, 0), M[:, 1], lm.GREEN, lw=1.8, hw=0.22, hl=0.45)
            frame(ax, lim)
            ax.set_title(label, fontsize=8.3, loc="center", pad=2)
            if c < 2:
                ax.annotate("", xy=(1.17, 0.5), xytext=(1.03, 0.5), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
        fig.text(0.01, 0.955 if r == 0 else 0.475, rowtitle, fontsize=9, color=lm.ACCENT,
                 fontweight="bold")
    lm.save(fig, __file__, "ch03_composition")


if __name__ == "__main__":
    fig_linear_vs_not()
    fig_basis_land()
    fig_gallery()
    fig_projection()
    fig_composition()
