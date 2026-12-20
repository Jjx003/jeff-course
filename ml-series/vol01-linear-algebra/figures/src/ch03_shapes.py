"""Chapter 3: non-square matrices and the outer-product view of a product.

Produces
  ch03_nonsquare.pdf      a 3x2 matrix lifts the plane into 3-D; a 2x3 matrix
                          draws a cube on flat paper (isometric projection)
  ch03_outer_product.pdf  a plus sign written as a sum of three outer products
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

lm.setup(accent="1A5276")
FAINT = "#D5D9DE"
GRIDC = "#9DB4C8"


def arrow2(ax, start, end, color, lw=2.0, ls="-", z=6):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)


def machine_arrow(fig, x0, x1, y, label):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=5,head_width=3",
                                       lw=1.2, color=lm.INK))
    fig.text((x0 + x1) / 2, y + 0.035, label, ha="center", va="bottom", fontsize=8.5)


def fig_nonsquare():
    M = np.array([[1.0, 0.0], [0.0, 1.0], [0.45, 0.75]])           # 3 x 2
    c, s = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
    P = np.array([[c, -c, 0.0], [-s, -s, 1.0]])                      # 2 x 3 (isometric)

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
    # --- (a) plane in, 3-D out
    ax0 = fig.add_axes([0.0, 0.1, 0.17, 0.7])
    for k in range(-2, 3):
        ax0.plot([k, k], [-2, 2], color=GRIDC, lw=0.5 if k else 0.9)
        ax0.plot([-2, 2], [k, k], color=GRIDC, lw=0.5 if k else 0.9)
    arrow2(ax0, (0, 0), (1, 0), lm.CORAL); arrow2(ax0, (0, 0), (0, 1), lm.GREEN)
    ax0.set_xlim(-2.1, 2.1); ax0.set_ylim(-2.1, 2.1); ax0.set_aspect("equal"); ax0.set_axis_off()
    ax0.text(0.5, -0.55, r"$\mathbf{e}_1$", color=lm.CORAL, fontsize=9, ha="center")
    ax0.text(-0.5, 0.5, r"$\mathbf{e}_2$", color=lm.GREEN, fontsize=9, ha="center")

    ax1 = fig.add_axes([0.19, 0.0, 0.31, 0.95], projection="3d", proj_type="ortho")
    t = np.linspace(-2, 2, 2)
    for k in range(-2, 3):
        a = np.column_stack([np.full(2, k), t]) @ M.T
        b = np.column_stack([t, np.full(2, k)]) @ M.T
        ax1.plot(*a.T, color=GRIDC, lw=0.5 if k else 0.9)
        ax1.plot(*b.T, color=GRIDC, lw=0.5 if k else 0.9)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    corners = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]]) @ M.T
    ax1.add_collection3d(Poly3DCollection([corners], facecolor=lm.ACCENT, alpha=0.07,
                                          edgecolor="none"))
    ax1.plot([0, 0], [0, 0], [-2.2, 2.4], color="#BBBBBB", lw=0.6, ls=(0, (3, 2)))
    ax1.text(0.05, 0, 2.45, r"$x_3$ (up)", fontsize=7.5, color=lm.GRAY)
    for col, colr in zip(M.T, [lm.CORAL, lm.GREEN]):
        ax1.quiver(0, 0, 0, *col, color=colr, lw=1.8, arrow_length_ratio=0.18)
    lb = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.5)
    ax1.text(1.2, -0.35, 0.3, r"$(1,0,0.45)^{\mathsf{T}}$", fontsize=7.5, color=lm.CORAL, bbox=lb)
    ax1.text(-1.2, 1.0, 1.3, r"$(0,1,0.75)^{\mathsf{T}}$", fontsize=7.5, color=lm.GREEN, bbox=lb)
    ax1.set_xlim(-2, 2); ax1.set_ylim(-2, 2); ax1.set_zlim(-2, 2)
    ax1.set_box_aspect((1, 1, 0.9), zoom=1.15)
    ax1.view_init(elev=20, azim=-60)
    ax1.set_axis_off()
    machine_arrow(fig, 0.165, 0.215, 0.45, r"$3\times 2$")
    fig.text(0.0, 0.97, r"(a) a $3\times 2$ matrix: the plane becomes a tilted sheet in 3-D",
             fontsize=8.3, va="top")

    # --- (b) cube in, flat drawing out
    ax2 = fig.add_axes([0.52, 0.02, 0.24, 0.85], projection="3d", proj_type="ortho")
    V = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    E = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(V[a] - V[b]).sum() == 1]
    for a, b in E:
        ax2.plot(*V[[a, b]].T, color=lm.ACCENT, lw=0.9)
    for v, colr in zip(np.eye(3), [lm.CORAL, lm.GREEN, lm.PURPLE]):
        ax2.quiver(0, 0, 0, *v, color=colr, lw=2.0, arrow_length_ratio=0.25)
    ax2.set_xlim(0, 1.2); ax2.set_ylim(0, 1.2); ax2.set_zlim(0, 1.2)
    ax2.view_init(elev=22, azim=-35)
    ax2.set_box_aspect((1, 1, 1), zoom=0.95)
    ax2.set_axis_off()

    ax3 = fig.add_axes([0.82, 0.1, 0.18, 0.72])
    W = V @ P.T
    for a, b in E:
        ax3.plot(*W[[a, b]].T, color=lm.ACCENT, lw=0.9, zorder=2)
    for col, colr in zip(P.T, [lm.CORAL, lm.GREEN, lm.PURPLE]):
        arrow2(ax3, (0, 0), col, colr, lw=1.8)
    ax3.set_xlim(-1.05, 1.05); ax3.set_ylim(-1.15, 1.15); ax3.set_aspect("equal")
    ax3.set_axis_off()
    machine_arrow(fig, 0.765, 0.825, 0.45, r"$2\times 3$")
    fig.text(0.53, 0.97, r"(b) a $2\times 3$ matrix: a cube drawn on paper", fontsize=8.3,
             va="top")
    lm.save(fig, __file__, "ch03_nonsquare")


def fig_outer_product():
    n = 9
    one = np.ones(n)
    cvec = np.zeros(n); cvec[3:6] = 1
    A = np.column_stack([one, cvec, -cvec])      # 9 x 3
    B = np.vstack([cvec, one, cvec])             # 3 x 9
    terms = [np.outer(A[:, k], B[k]) for k in range(3)]
    total = A @ B
    assert np.allclose(total, sum(terms))
    cm = LinearSegmentedColormap.from_list("lm_div2", [lm.CORAL, "#FFFFFF", lm.ACCENT])

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.75))
    size = 0.135             # heatmap width (figure fraction)
    strip = size / n         # one cell
    xs = [0.035, 0.29, 0.545, 0.80]
    y0 = 0.08
    aspect = lm.WIDTHS["wide"] / 1.75
    h = size * aspect

    def heat(x, M):
        ax = fig.add_axes([x, y0, size, h])
        ax.imshow(M, cmap=cm, vmin=-1, vmax=1)
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="#E6E8EB", lw=0.4)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)
        return ax

    def vec(x, y, w, hh, v, vertical):
        ax = fig.add_axes([x, y, w, hh])
        ax.imshow(v.reshape(-1, 1) if vertical else v.reshape(1, -1), cmap=cm, vmin=-1, vmax=1,
                  aspect="auto")
        ax.tick_params(length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)

    labels = [r"$\mathbf{a}_1\mathbf{r}_1^{\mathsf{T}}$", r"$\mathbf{a}_2\mathbf{r}_2^{\mathsf{T}}$",
              r"$\mathbf{a}_3\mathbf{r}_3^{\mathsf{T}}$"]
    for k in range(3):
        x = xs[k]
        heat(x, terms[k])
        vec(x - strip * 1.6, y0, strip, h, A[:, k], True)
        vec(x, y0 + h + 0.035, size, strip * aspect, B[k], False)
        fig.text(x - strip * 1.1, y0 + h + 0.035 + strip * aspect / 2,
                 rf"$\mathbf{{a}}_{k+1}$", ha="right", va="center", fontsize=8,
                 color=lm.INK)
        fig.text(x + size + 0.01, y0 + h + 0.035 + strip * aspect / 2,
                 rf"$\mathbf{{r}}_{k+1}^{{\mathsf{{T}}}}$", ha="left", va="center",
                 fontsize=8, color=lm.INK)
        fig.text(x + size / 2, y0 - 0.045, labels[k], ha="center", va="top", fontsize=8.5)
        fig.text(x + size + 0.058, y0 + h / 2, "+" if k < 2 else "=", ha="center",
                 va="center", fontsize=14, color=lm.INK)
    heat(xs[3], total)
    fig.text(xs[3] + size / 2, y0 - 0.045, r"$\mathbf{A}\mathbf{B}$", ha="center", va="top",
             fontsize=8.5)
    lm.save(fig, __file__, "ch03_outer_product")


if __name__ == "__main__":
    fig_nonsquare()
    fig_outer_product()
