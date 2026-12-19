"""Chapter 4: what a singular matrix does to the plane.

Produces
  ch04_collapse.pdf  A = [[2,4],[1,2]] crushes every line parallel to the null space
                     to a single point on the column-space line
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

lm.setup(accent="1A5276")
FAINT = "#E3E7EC"
LB = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.6)


def fig_collapse():
    A = np.array([[2.0, 4.0], [1.0, 2.0]])
    nul = np.array([-2.0, 1.0]) / np.sqrt(5)          # null-space direction
    ks = np.arange(-2, 3)                               # lines x1 + 2 x2 = k
    cm = LinearSegmentedColormap.from_list("c", [lm.BLUE, lm.GREEN, lm.GOLD])
    cols = {k: cm((k + 2) / 4) for k in ks}
    cols[0] = lm.CORAL

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
    ax0 = fig.add_axes([0.0, 0.02, 0.42, 0.86])
    ax1 = fig.add_axes([0.56, 0.02, 0.44, 0.86])
    lim = 3.2
    for ax in (ax0, ax1):
        for g in range(-4, 5):
            ax.axhline(g, color=FAINT, lw=0.5, zorder=0)
            ax.axvline(g, color=FAINT, lw=0.5, zorder=0)
        ax.axhline(0, color="#9AA3AD", lw=0.7, zorder=1)
        ax.axvline(0, color="#9AA3AD", lw=0.7, zorder=1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    # input plane: parallel lines, each a "solution set"
    t = np.linspace(-6, 6, 2)
    for k in ks:
        p0 = np.array([k, 0.0])                          # x1 + 2 x2 = k passes (k, 0)
        pts = p0[None, :] + t[:, None] * nul[None, :]
        ax0.plot(pts[:, 0], pts[:, 1], color=cols[k], lw=3.0 if k == 0 else 1.8,
                 zorder=4 if k == 0 else 3)
        # sample points on the line
        for s in (-1.2, 0.0, 1.2):
            q = p0 + s * nul * 1.6
            if abs(q[0]) < lim - 0.1 and abs(q[1]) < 2.5:
                ax0.plot(*q, "o", ms=3.6, color=cols[k], zorder=5, mec="white", mew=0.5)
    ax0.text(1.45, -0.72, "null space: all of it lands on $\\mathbf{0}$", color=lm.CORAL,
             fontsize=7.8, ha="center", va="center", rotation=-26.57,
             rotation_mode="anchor", bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
             zorder=9)
    ax0.text(3.1, 2.45, "each line: all the inputs\nthat share one output", fontsize=8,
             color=lm.INK, ha="right", va="top", bbox=LB, zorder=9)
    ax0.set_title("(a) input space $\\mathbb{R}^2$", loc="left", fontsize=9)

    # output plane: column-space line, one dot per input line
    u = np.array([2.0, 1.0]) / np.sqrt(5)
    ax1.plot([-6 * u[0], 6 * u[0]], [-6 * u[1], 6 * u[1]], color=lm.GOLD, lw=6,
             alpha=0.35, solid_capstyle="butt", zorder=1)
    for k in ks:
        img = A @ np.array([k, 0.0])        # every point of line k lands here: k*(2,1)
        assert np.allclose(A @ (np.array([k, 0.0]) + 0.7 * nul), img)
        ax1.plot(*img, "o", ms=8 if k == 0 else 6.5, color=cols[k], zorder=6,
                 mec="white", mew=0.8)
    # images are k*(2,1), up to (+-4, +-2), so the output window is wider
    ax1.set_xlim(-4.6, 4.6); ax1.set_ylim(-3.75, 3.75)
    ax1.text(4.5, 0.35, "column space\n(all reachable outputs)", color=lm.WARN, fontsize=8,
             ha="right", va="top", bbox=LB, zorder=9)
    b = np.array([-1.0, 2.0])
    ax1.plot(*b, marker="X", ms=8, color=lm.ACCENT, zorder=7, mec="white", mew=0.6)
    ax1.text(b[0] + 0.25, b[1] + 0.15, "$\\mathbf{b}=(-1,2)^{\\mathsf{T}}$:\nno input lands here",
             fontsize=8, color=lm.ACCENT, va="bottom", bbox=LB, zorder=9)
    ax1.text(0.25, -0.45, "$\\mathbf{0}$", color=lm.CORAL, fontsize=9, zorder=9)
    ax1.set_title("(b) output space $\\mathbb{R}^2$", loc="left", fontsize=9)

    fig.patches.append(FancyArrowPatch((0.435, 0.47), (0.545, 0.47), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=6,head_width=3.5",
                                       lw=1.3, color=lm.INK))
    fig.text(0.49, 0.52, r"$\mathbf{A}$", ha="center", fontsize=10)
    fig.text(0.49, 0.36, "crushes each\nline to a dot", ha="center", va="top", fontsize=7.5,
             color=lm.GRAY)
    lm.save(fig, __file__, "ch04_collapse")


if __name__ == "__main__":
    fig_collapse()
