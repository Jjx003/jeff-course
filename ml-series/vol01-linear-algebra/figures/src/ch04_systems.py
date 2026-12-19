"""Chapter 4: linear systems seen as rows and as columns.

Produces
  ch04_two_pictures.pdf   row picture (two lines meet) vs column picture (mix the columns)
  ch04_three_outcomes.pdf one / none / infinitely many solutions, rows and columns
  ch04_elimination.pdf    row operations swing the lines about the fixed solution point
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")
FAINT = "#E3E7EC"
GRIDC = "#B7C7D6"
ROW1, ROW2 = lm.BLUE, lm.PURPLE
LB = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.6)


def arrow(ax, start, end, color, lw=2.0, ls="-", z=6, hw=0.22, hl=0.45):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)


def axes_cross(ax, lim):
    ax.axhline(0, color="#9AA3AD", lw=0.7, zorder=1)
    ax.axvline(0, color="#9AA3AD", lw=0.7, zorder=1)
    for k in range(int(np.floor(lim[0])), int(np.ceil(lim[1])) + 1):
        ax.axhline(k, color=FAINT, lw=0.5, zorder=0)
        ax.axvline(k, color=FAINT, lw=0.5, zorder=0)


def line(ax, a, b, c, color, lim, lw=1.8, ls="-", alpha=1.0, z=3):
    """Draw a*x1 + b*x2 = c over the window."""
    xs = np.linspace(lim[0] - 1, lim[1] + 1, 400)
    if abs(b) > 1e-12:
        ax.plot(xs, (c - a * xs) / b, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z)
    else:
        ax.plot([c / a, c / a], [lim[0] - 1, lim[1] + 1], color=color, lw=lw, ls=ls,
                alpha=alpha, zorder=z)


def setwin(ax, xl, yl):
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def column_grid(ax, c1, c2, n=6, color=GRIDC):
    for k in range(-n, n + 1):
        p = np.array([k * c1 - n * c2, k * c1 + n * c2])
        q = np.array([k * c2 - n * c1, k * c2 + n * c1])
        ax.plot(p[:, 0], p[:, 1], color=color, lw=0.5, zorder=0)
        ax.plot(q[:, 0], q[:, 1], color=color, lw=0.5, zorder=0)


# ------------------------------------------------------------------
def fig_two_pictures():
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.0))
    fig.subplots_adjust(wspace=0.12, left=0.01, right=0.99, top=0.9, bottom=0.02)

    # (a) rows
    xl, yl = (-1.2, 4.2), (-1.2, 4.2)
    axes_cross(ax0, (-2, 5))
    line(ax0, 2, -1, 3, ROW1, xl)
    line(ax0, 1, 1, 3, ROW2, xl)
    ax0.plot(2, 1, "o", ms=6.5, color=lm.ACCENT, zorder=8)
    ax0.text(2.3, 1.0, r"$(2,1)$", color=lm.ACCENT, fontsize=9.5, va="center", bbox=LB, zorder=9)
    ax0.text(3.15, 3.55, r"$2x_1 - x_2 = 3$", color=ROW1, fontsize=9, ha="right", bbox=LB)
    ax0.text(-1.1, 2.75, r"$x_1 + x_2 = 3$", color=ROW2, fontsize=9, bbox=LB)
    ax0.text(4.1, -0.25, r"$x_1$", fontsize=8.5, color="#6B737C", ha="right", va="top")
    ax0.text(0.12, 4.1, r"$x_2$", fontsize=8.5, color="#6B737C", va="top")
    setwin(ax0, xl, yl)
    ax0.set_title("(a) row picture: one line per equation", loc="left", fontsize=9)

    # (b) columns
    c1, c2, b = np.array([2.0, 1.0]), np.array([-1.0, 1.0]), np.array([3.0, 3.0])
    xl, yl = (-1.6, 4.4), (-0.9, 4.1)
    ax1.axhline(0, color="#C9CED4", lw=0.6, zorder=0)
    ax1.axvline(0, color="#C9CED4", lw=0.6, zorder=0)
    column_grid(ax1, c1, c2)
    arrow(ax1, (0, 0), c1, lm.CORAL, lw=1.6, ls=(0, (3, 2)))
    arrow(ax1, c1, 2 * c1, lm.CORAL, lw=1.6, ls=(0, (3, 2)))
    arrow(ax1, 2 * c1, b, lm.GREEN, lw=1.6, ls=(0, (3, 2)))
    arrow(ax1, (0, 0), c1, lm.CORAL, lw=2.4, z=7)
    arrow(ax1, (0, 0), c2, lm.GREEN, lw=2.4, z=7)
    arrow(ax1, (0, 0), b, lm.ACCENT, lw=2.4, z=8)
    ax1.text(1.05, 0.15, r"$\mathbf{a}_1=(2,1)^{\mathsf{T}}$", color=lm.CORAL, fontsize=8.5,
             va="top", bbox=LB, zorder=9)
    ax1.text(-1.5, 1.25, r"$\mathbf{a}_2=(-1,1)^{\mathsf{T}}$", color=lm.GREEN, fontsize=8.5,
             bbox=LB, zorder=9)
    ax1.text(3.05, 3.15, r"$\mathbf{b}=(3,3)^{\mathsf{T}}$", color=lm.ACCENT, fontsize=9,
             bbox=LB, zorder=9)
    ax1.text(3.0, 1.35, r"$2\mathbf{a}_1$", color=lm.CORAL, fontsize=8.5, bbox=LB, zorder=9)
    ax1.text(3.7, 2.35, r"$+\,1\mathbf{a}_2$", color=lm.GREEN, fontsize=8.5, bbox=LB, zorder=9)
    setwin(ax1, xl, yl)
    ax1.set_title("(b) column picture: mix the columns to reach $\\mathbf{b}$", loc="left",
                  fontsize=9)
    lm.save(fig, __file__, "ch04_two_pictures")


# ------------------------------------------------------------------
def fig_three_outcomes():
    fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 4.25))
    fig.subplots_adjust(wspace=0.08, hspace=0.12, left=0.06, right=0.995, top=0.93,
                        bottom=0.01)
    cases = [
        ("(a) exactly one", np.array([[2.0, -1], [1, 1]]), np.array([3.0, 3])),
        ("(b) none", np.array([[2.0, 4], [1, 2]]), np.array([2.0, 3])),
        ("(c) infinitely many", np.array([[2.0, 4], [1, 2]]), np.array([-1.0, -0.5])),
    ]
    xl, yl = (-1.5, 4.5), (-1.5, 4.5)
    for j, (title, A, b) in enumerate(cases):
        ax = axs[0, j]
        axes_cross(ax, (-2, 5))
        line(ax, A[0, 0], A[0, 1], b[0], ROW1, xl, lw=2.0)
        if j == 2:
            line(ax, A[1, 0], A[1, 1], b[1], ROW2, xl, lw=2.0, ls=(0, (4, 3)))
        else:
            line(ax, A[1, 0], A[1, 1], b[1], ROW2, xl, lw=2.0)
        setwin(ax, xl, yl)
        ax.set_title(title, loc="left", fontsize=9)
        if j == 0:
            ax.plot(2, 1, "o", ms=6, color=lm.ACCENT, zorder=8)
            ax.text(2.25, 0.8, "one crossing", fontsize=8, color=lm.ACCENT, va="top", bbox=LB)
        elif j == 1:
            ax.text(-1.3, 4.0, "parallel:\nnever meet", fontsize=8, color=lm.INK, va="top",
                    bbox=LB, zorder=9)
            ax.text(-1.3, -1.3, r"$2x_1+4x_2=2$", fontsize=8, color=ROW1, ha="left",
                    bbox=LB, zorder=9)
            ax.text(4.4, 1.25, r"$x_1+2x_2=3$", fontsize=8, color=ROW2, ha="right",
                    bbox=LB, zorder=9)
        else:
            ax.text(-1.3, 4.0, "the same line:\nevery point works", fontsize=8,
                    color=lm.INK, va="top", bbox=LB, zorder=9)
            for s in np.linspace(-1, 4, 6):
                ax.plot(s, (-0.5 - s) / 2, "o", ms=3.5, color=lm.ACCENT, zorder=8)

        ax = axs[1, j]
        c1, c2 = A[:, 0], A[:, 1]
        ax.axhline(0, color="#C9CED4", lw=0.6, zorder=0)
        ax.axvline(0, color="#C9CED4", lw=0.6, zorder=0)
        if j == 0:
            column_grid(ax, c1, c2)
            arrow(ax, (0, 0), c2, lm.GREEN, lw=2.2, z=7)
            arrow(ax, (0, 0), c1, lm.CORAL, lw=2.2, z=7)
            ax.text(1.8, 2.9, "every $\\mathbf{b}$\nreachable", fontsize=8, ha="right",
                    va="bottom", bbox=LB, zorder=9)
        else:
            u = c1 / np.linalg.norm(c1)
            ax.plot([-6 * u[0], 6 * u[0]], [-6 * u[1], 6 * u[1]], color=lm.GOLD, lw=5,
                    alpha=0.35, solid_capstyle="butt", zorder=1)
            arrow(ax, (0, 0), c2, lm.GREEN, lw=2.2, z=6)
            arrow(ax, (0, 0), c1, lm.CORAL, lw=2.6, z=7)
            ax.text(4.4, -1.35, "columns share\none line", fontsize=8, va="bottom",
                    ha="right", color=lm.WARN, bbox=LB, zorder=9)
        arrow(ax, (0, 0), b, lm.ACCENT, lw=2.0, z=8, ls=(0, (1, 0)))
        if j == 1:
            ax.text(b[0] - 0.15, b[1] + 0.15, r"$\mathbf{b}$ off the line", fontsize=8,
                    color=lm.ACCENT, ha="center", va="bottom", bbox=LB, zorder=9)
        elif j == 2:
            ax.text(b[0] + 0.1, b[1] - 0.35, r"$\mathbf{b}$ on it", fontsize=8,
                    color=lm.ACCENT, va="top", ha="center", bbox=LB, zorder=9)
        else:
            ax.text(b[0] + 0.1, b[1] + 0.1, r"$\mathbf{b}$", fontsize=9, color=lm.ACCENT,
                    bbox=LB, zorder=9)
        setwin(ax, (-1.5, 4.5), (-1.5, 4.5))
    fig.text(0.012, 0.72, "rows", rotation=90, fontsize=9, color=lm.GRAY, va="center")
    fig.text(0.012, 0.25, "columns", rotation=90, fontsize=9, color=lm.GRAY, va="center")
    # b doesn't fit in (b) window? (2,8) is off the top: draw clipped arrow is fine.
    lm.save(fig, __file__, "ch04_three_outcomes")


# ------------------------------------------------------------------
def fig_elimination():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.45))
    fig.subplots_adjust(wspace=0.06, left=0.005, right=0.995, top=0.8, bottom=0.02)
    xl, yl = (-2.3, 4.4), (-1.4, 3.4)
    stages = [
        ("(a) start", [(2, -1, 3, ROW1), (1, 1, 3, ROW2)], [],
         [r"$2x_1 - x_2 = 3$", r"$x_1 + x_2 = 3$"]),
        ("(b) row 2 $-\\,\\frac{1}{2}$ row 1", [(2, -1, 3, ROW1), (0, 1.5, 1.5, ROW2)],
         [(1, 1, 3, ROW2)], [r"$2x_1 - x_2 = 3$", r"$\frac{3}{2}x_2 = \frac{3}{2}$"]),
        ("(c) row 1 $+\\,\\frac{2}{3}$ row 2", [(2, 0, 4, ROW1), (0, 1.5, 1.5, ROW2)],
         [(2, -1, 3, ROW1)], [r"$2x_1 = 4$", r"$\frac{3}{2}x_2 = \frac{3}{2}$"]),
    ]
    for ax, (title, lines, ghosts, labels) in zip(axs, stages):
        axes_cross(ax, (-2, 5))
        for (a, b_, c, col) in ghosts:
            line(ax, a, b_, c, col, xl, lw=1.4, ls=(0, (2, 2)), alpha=0.45)
        for (a, b_, c, col) in lines:
            line(ax, a, b_, c, col, xl, lw=2.0)
        ax.plot(2, 1, "o", ms=6, color=lm.ACCENT, zorder=8)
        setwin(ax, xl, yl)
        ax.set_title(title, loc="left", fontsize=9)
        ax.text(-2.2, -1.25, labels[0], color=ROW1, fontsize=8.5, bbox=LB, zorder=9)
        ax.text(-2.2, -0.6, labels[1], color=ROW2, fontsize=8.5, bbox=LB, zorder=9)
    # rotation hints
    for ax, (cx, cy, ha, txt) in zip(axs[1:], [(3.3, 2.15, "center", "line 2 swings\nto horizontal"),
                                                (-2.2, 3.25, "left", "line 1 swings\nto vertical")]):
        ax.text(cx, cy, txt, fontsize=7.8, color=lm.GRAY, ha=ha, va="top", bbox=LB,
                zorder=9)
    axs[0].text(2.4, 0.95, r"$(2,1)$", color=lm.ACCENT, fontsize=9, va="center")
    lm.save(fig, __file__, "ch04_elimination")


if __name__ == "__main__":
    fig_two_pictures()
    fig_three_outcomes()
    fig_elimination()
