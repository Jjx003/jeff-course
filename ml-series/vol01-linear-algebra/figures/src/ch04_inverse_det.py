"""Chapter 4: undoing machines, and the determinant as area/volume scaling.

Produces
  ch04_inverse.pdf        A then A^{-1} restores the grid; a singular S cannot be undone
  ch04_det_area.pdf       (a) area of a parallelogram = ad - bc, (b) every shape scales
                          by the same factor, (c) a negative determinant flips orientation
  ch04_parallelepiped.pdf elimination shears a 3-D box without changing its volume
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Ellipse, Circle, Arc
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

lm.setup(accent="1A5276")
FAINT = "#E3E7EC"
GRIDC = "#A9BFD3"
LB = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.6)

# The letter F (no mirror symmetry), in the unit square-ish region.
F_SHAPE = np.array([[0.0, 0.0], [0.25, 0.0], [0.25, 0.45], [0.6, 0.45], [0.6, 0.68],
                    [0.25, 0.68], [0.25, 0.85], [0.75, 0.85], [0.75, 1.08], [0.0, 1.08]])
F_SHAPE = F_SHAPE + np.array([0.35, 0.3])


def arrow(ax, start, end, color, lw=2.0, ls="-", z=6):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)


def clean(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def warped_grid(ax, M, n=4, color=GRIDC, lw=0.6):
    t = np.linspace(-n, n, 2)
    for k in range(-n, n + 1):
        for seg in (np.column_stack([np.full(2, k), t]), np.column_stack([t, np.full(2, k)])):
            w = seg @ M.T
            ax.plot(w[:, 0], w[:, 1], color=color, lw=1.0 if k == 0 else lw, zorder=1)


def draw_F(ax, M, color=lm.GOLD, alpha=0.85):
    ax.add_patch(Polygon(F_SHAPE @ M.T, closed=True, facecolor=color, edgecolor="#8A6A10",
                         lw=0.6, alpha=alpha, zorder=4))


def machine_arrow(fig, x0, x1, y, label, color=lm.INK):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=5,head_width=3",
                                       lw=1.2, color=color))
    fig.text((x0 + x1) / 2, y + 0.025, label, ha="center", va="bottom", fontsize=9,
             color=color)


# ------------------------------------------------------------------
def fig_inverse():
    A = np.array([[2.0, -1.0], [1.0, 1.0]])
    Ainv = np.linalg.inv(A)
    S = np.array([[1.0, 2.0], [0.5, 1.0]])
    I = np.eye(2)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 4.3))
    w, h = 0.25, 0.4
    xs = [0.0, 0.375, 0.75]
    rows = [0.53, 0.04]
    lim = 2.6
    panels = []
    for r in rows:
        for x in xs:
            ax = fig.add_axes([x, r, w, h])
            clean(ax, lim)
            panels.append(ax)

    # row 1: invertible
    for ax, M in zip(panels[:3], [I, A, Ainv @ A]):
        warped_grid(ax, M)
        draw_F(ax, M)
        arrow(ax, (0, 0), M[:, 0], lm.CORAL, lw=1.8)
        arrow(ax, (0, 0), M[:, 1], lm.GREEN, lw=1.8)
    machine_arrow(fig, 0.262, 0.363, 0.73, r"$\mathbf{A}$")
    machine_arrow(fig, 0.637, 0.738, 0.73, r"$\mathbf{A}^{-1}$")
    fig.text(0.0, 0.97, r"(a) invertible: $\mathbf{A}^{-1}$ puts every point back",
             fontsize=9, va="top")

    # row 2: singular
    for ax, M in zip(panels[3:5], [I, S]):
        warped_grid(ax, M)
        draw_F(ax, M, alpha=0.9)
        arrow(ax, (0, 0), M[:, 0], lm.CORAL, lw=1.8)
        arrow(ax, (0, 0), M[:, 1], lm.GREEN, lw=1.8)
    machine_arrow(fig, 0.262, 0.363, 0.24, r"$\mathbf{S}$")
    machine_arrow(fig, 0.637, 0.738, 0.24, r"?", color=lm.CORAL)
    panels[4].plot(1.0, 0.5, "o", ms=6, color=lm.CORAL, mec="white", mew=0.7, zorder=8)
    panels[4].text(1.05, 0.2, r"$\mathbf{y}$", color=lm.CORAL, fontsize=9, va="top", zorder=9)
    panels[4].text(2.5, -2.45, "the whole plane\nflattened onto a line", fontsize=7.8,
                   ha="right", va="bottom", color=lm.GRAY, bbox=LB, zorder=9)
    # panel 6: all the inputs that S sends to one output y
    ax = panels[5]
    for g in range(-4, 5):
        ax.axhline(g, color=FAINT, lw=0.5, zorder=0)
        ax.axvline(g, color=FAINT, lw=0.5, zorder=0)
    ax.axhline(0, color="#9AA3AD", lw=0.7); ax.axvline(0, color="#9AA3AD", lw=0.7)
    y = np.array([1.0, 0.5])                     # = S (1, 0)
    d = np.array([-2.0, 1.0]) / np.sqrt(5)
    p0 = np.array([1.0, 0.0])
    tt = np.linspace(-5, 5, 2)
    L = p0 + tt[:, None] * d
    ax.plot(L[:, 0], L[:, 1], color=lm.CORAL, lw=2.0, zorder=3)
    for s in (-2.4, -1.2, 0.0, 1.2):
        q = p0 + s * d
        ax.plot(*q, "o", ms=5, color=lm.CORAL, mec="white", mew=0.6, zorder=5)
    ax.text(-2.5, -0.75, "every point on this\nline is sent to $\\mathbf{y}$:\nwhich one was\nthe input?",
            fontsize=7.8, va="top", color=lm.CORAL, bbox=LB, zorder=9)
    fig.text(0.0, 0.48, r"(b) singular: $\mathbf{S}$ merges points, so nothing can undo it",
             fontsize=9, va="top")
    lm.save(fig, __file__, "ch04_inverse")


# ------------------------------------------------------------------
def fig_det_area():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.55))
    fig.subplots_adjust(wspace=0.1, left=0.005, right=0.995, top=0.86, bottom=0.02)

    # (a) box minus pieces
    ax = axs[0]
    a, c, b, d = 3.0, 1.0, 1.0, 2.0          # u = (a, c), v = (b, d)
    u, v = np.array([a, c]), np.array([b, d])
    box = np.array([[0, 0], [a + b, 0], [a + b, c + d], [0, c + d]])
    ax.add_patch(Polygon(box, closed=True, facecolor="none", edgecolor=lm.GRAY, lw=0.8,
                         ls=(0, (3, 2))))
    grey = "#DDE2E8"
    pieces = [
        [[0, 0], [a, 0], [a, c]],                                  # triangle under u
        [[b, c + d], [a + b, c + d], [b, d]],                       # top triangle (mirror)
        [[0, 0], [b, d], [0, d]],                                   # triangle left of v
        [[a + b, c + d], [a, c], [a + b, c]],                       # right triangle
        [[0, d], [b, d], [b, c + d], [0, c + d]],                   # top-left rectangle
        [[a, 0], [a + b, 0], [a + b, c], [a, c]],                   # bottom-right rect
    ]
    for pc in pieces:
        ax.add_patch(Polygon(pc, closed=True, facecolor=grey, edgecolor="white", lw=0.8,
                             zorder=1))
    par = np.array([[0, 0], u, u + v, v])
    ax.add_patch(Polygon(par, closed=True, facecolor=lm.GOLD, alpha=0.55, edgecolor="none",
                         zorder=2))
    arrow(ax, (0, 0), u, lm.CORAL, lw=2.0)
    arrow(ax, (0, 0), v, lm.GREEN, lw=2.0)
    ax.text(1.5, 0.2, r"$\frac{1}{2}ac$", fontsize=8, ha="center", color="#555")
    ax.text(2.1, 2.72, r"$\frac{1}{2}ac$", fontsize=8, ha="center", color="#555")
    ax.text(0.27, 1.45, r"$\frac{1}{2}bd$", fontsize=8, ha="center", color="#555")
    ax.text(3.73, 1.55, r"$\frac{1}{2}bd$", fontsize=8, ha="center", color="#555")
    ax.text(0.5, 2.5, r"$bc$", fontsize=8, ha="center", va="center", color="#555")
    ax.text(3.5, 0.5, r"$bc$", fontsize=8, ha="center", va="center", color="#555")
    ax.text(2.0, 1.5, "area\n$=ad-bc$", fontsize=8.5, ha="center", va="center",
            color="#6B4E00")
    ax.text(2.95, 0.5, r"$(a,c)$", color=lm.CORAL, fontsize=8, ha="right", va="bottom")
    ax.text(1.15, 1.95, r"$(b,d)$", color=lm.GREEN, fontsize=8, ha="left", va="top")
    ax.set_xlim(-0.2, 4.3); ax.set_ylim(-0.35, 3.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) box minus six pieces", loc="left", fontsize=9)

    # (b) every shape scales by |det|
    ax = axs[1]
    A = np.array([[2.0, -1.0], [1.0, 1.0]])
    for g in range(-4, 5):
        ax.axhline(g, color=FAINT, lw=0.5, zorder=0)
        ax.axvline(g, color=FAINT, lw=0.5, zorder=0)
    warped_grid(ax, A, color=GRIDC)
    sq = np.array([[0, -1], [1, -1], [1, 0], [0, 0.0]])
    ax.add_patch(Polygon(sq @ A.T, closed=True, facecolor=lm.ACCENT, alpha=0.28,
                         edgecolor=lm.ACCENT, lw=1.0, zorder=3))
    r, c0 = np.sqrt(0.5 / np.pi), np.array([-1.0, 0.5])   # disk of area 0.5
    th = np.linspace(0, 2 * np.pi, 200)
    img = (c0 + r * np.column_stack([np.cos(th), np.sin(th)])) @ A.T
    ax.fill(img[:, 0], img[:, 1], facecolor=lm.CORAL, alpha=0.3, edgecolor=lm.CORAL, lw=1.0,
            zorder=3)
    ax.text(3.7, -1.15, "a unit square\nbecomes a\nparallelogram\nof area $3$", fontsize=7.8, color=lm.ACCENT,
            ha="right", va="top", bbox=LB, zorder=9)
    ax.text(-3.7, 2.7, "a disk of area $%.1f$\nbecomes an ellipse\nof area $%.1f$" % (np.pi * r * r,
            3 * np.pi * r * r), fontsize=7.8, color=lm.CORAL, va="top", bbox=LB, zorder=9)
    ax.set_xlim(-3.8, 3.8); ax.set_ylim(-2.85, 2.85); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(r"(b) $\det\mathbf{A}=3$: every area $\times 3$", loc="left", fontsize=9)

    # (c) orientation flip
    ax = axs[2]
    M = np.array([[-1.0, 0.0], [0.0, 1.0]])
    for g in range(-4, 5):
        ax.axhline(g, color=FAINT, lw=0.5, zorder=0)
        ax.axvline(g, color=FAINT, lw=0.5, zorder=0)
    ax.axvline(0, color="#9AA3AD", lw=0.7, zorder=1)
    ax.add_patch(Polygon(F_SHAPE, closed=True, facecolor="none", edgecolor="#8A6A10", lw=0.8,
                         ls=(0, (2, 1.5)), zorder=3))
    draw_F(ax, M)
    arrow(ax, (0, 0), (1, 0), lm.CORAL, lw=1.1, ls=(0, (2, 1.5)))
    arrow(ax, (0, 0), (0, 1), lm.GREEN, lw=1.1, ls=(0, (2, 1.5)))
    arrow(ax, (0, 0), M[:, 0], lm.CORAL, lw=2.0)
    arrow(ax, (0, 0), M[:, 1], lm.GREEN, lw=2.0)
    for start, end, rad, col, ls in [((0.75, 0.08), (0.08, 0.75), 0.45, lm.GRAY, (0, (2, 1.5))),
                                     ((-0.75, -0.08), (-0.08, 0.75), -0.45, lm.INK, "-")]:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(
            arrowstyle="-|>,head_length=0.35,head_width=0.16", color=col, lw=0.9, ls=ls,
            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0), zorder=7)
    ax.text(0.2, -0.22, "dashed: before,\n$\\mathbf{e}_1\\to\\mathbf{e}_2$ turns\nanticlockwise",
            fontsize=7.6, color=lm.GRAY, va="top", ha="left", bbox=LB, zorder=9)
    ax.text(-0.2, -0.22, "solid: after,\nthe turn is now\nclockwise",
            fontsize=7.6, color=lm.INK, va="top", ha="right", bbox=LB, zorder=9)
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.05, 1.85); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(r"(c) $\det = -1$: a mirror image", loc="left", fontsize=9)
    lm.save(fig, __file__, "ch04_det_area")


# ------------------------------------------------------------------
def box3d(ax, M, color, alpha=0.30):
    V = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ M.T
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4],
             [1, 3, 7, 5]]
    ax.add_collection3d(Poly3DCollection([V[f] for f in faces], facecolor=color, alpha=alpha,
                                         edgecolor=lm.INK, linewidths=0.5))
    for col, c in zip(M.T, [lm.CORAL, lm.GREEN, lm.PURPLE]):
        ax.quiver(0, 0, 0, *col, color=c, lw=2.0, arrow_length_ratio=0.15)


def fig_parallelepiped():
    A = np.array([[1.0, 1, 0], [2, 3, 1], [1, 2, 3]])
    U = np.array([[1.0, 1, 0], [0, 1, 1], [0, 0, 2]])
    D = np.diag([1.0, 1, 2])
    for M in (A, U, D):
        assert np.isclose(np.linalg.det(M), 2.0)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
    titles = [r"(a) columns of $\mathbf{A}$", r"(b) after the forward sweep: $\mathbf{U}$",
              r"(c) after clearing upwards: $\mathbf{D}$"]
    steps = ["", r"$R_2-2R_1,\ R_3-R_1,\ R_3-R_2$", r"$R_2-\frac{1}{2}R_3,\ R_1-R_2$"]
    for i, (M, t) in enumerate(zip([A, U, D], titles)):
        ax = fig.add_axes([i / 3 - 0.01, -0.04, 1 / 3 + 0.02, 0.92], projection="3d")
        box3d(ax, M, lm.ACCENT)
        ax.set_xlim(0, 3); ax.set_ylim(0, 6); ax.set_zlim(0, 6)
        ax.set_box_aspect((3, 6, 6), zoom=1.15)
        ax.view_init(elev=24, azim=-40)
        ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 2, 4, 6]); ax.set_zticks([0, 2, 4, 6])
        ax.tick_params(labelsize=7, pad=-2)
        ax.set_xlabel("$x_1$", fontsize=8, labelpad=-9)
        ax.set_ylabel("$x_2$", fontsize=8, labelpad=-8)
        ax.set_zlabel("$x_3$", fontsize=8, labelpad=-9)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.97, 0.975, 0.98, 1.0))
            axis.pane.set_edgecolor("#DDDDDD")
            axis._axinfo["grid"]["color"] = "#E6E6E6"
            axis._axinfo["grid"]["linewidth"] = 0.4
        fig.text(i / 3 + 0.01, 0.985, t, fontsize=8.5, va="top")
        fig.text(i / 3 + 0.01, 0.9, "volume $= %.0f$" % abs(np.linalg.det(M)), fontsize=8,
                 color=lm.ACCENT, va="top")
        if steps[i]:
            fig.text(i / 3 + 0.01, 0.83, steps[i], fontsize=7.2, color=lm.GRAY, va="top")
    lm.save(fig, __file__, "ch04_parallelepiped")


if __name__ == "__main__":
    fig_inverse()
    fig_det_area()
    fig_parallelepiped()
