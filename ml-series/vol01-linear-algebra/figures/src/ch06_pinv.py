"""Chapter 6: what the pseudoinverse chooses.

Produces
  ch06_pinv.pdf  (a) x1 + 2 x2 = 5 has a whole line of solutions; A^+ b = (1, 2)
                 is the one closest to the origin, in the row space.
                 (b)-(c) the singular matrix A = [[2, 4], [1, 2]] and b = (3, 4):
                 (b) output side: b is projected onto the column space, p = (4, 2);
                 (c) input side: every x on a line solves A x = p; A^+ picks the
                 one in the row space, x+ = (0.4, 0.8).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")
FAINT = "#D5D9DE"
LBL = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.4)


def arrow(ax, start, end, color, lw=1.6, z=6, hw=0.18, hl=0.36, ls="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)


def base(ax, lim):
    ax.plot([lim[0], lim[1]], [0, 0], color=FAINT, lw=0.8, zorder=0)
    ax.plot([0, 0], [lim[2], lim[3]], color=FAINT, lw=0.8, zorder=0)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.set_axis_off()


def right_angle(ax, at, d1, d2, size):
    d1 = np.asarray(d1, float) / np.linalg.norm(d1); d2 = np.asarray(d2, float) / np.linalg.norm(d2)
    pts = np.array([at + size * d1, at + size * (d1 + d2), at + size * d2])
    ax.plot(pts[:, 0], pts[:, 1], color=lm.INK, lw=0.6, zorder=7)


def fig_pinv():
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.35))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.88, wspace=0.08)

    # (a) underdetermined
    ax = axes[0]
    lim = (-2.6, 4.6, -1.2, 4.2)
    base(ax, lim)
    t = np.linspace(-3, 6, 2)
    ax.plot(t, (5 - t) / 2, color=lm.GOLD, lw=1.8, zorder=2)
    ax.text(2.3, 1.95, r"all solutions of" "\n" r"$x_1 + 2x_2 = 5$", color=lm.WARN, fontsize=7.5)
    rs = np.array([1, 2]) / np.sqrt(5)
    ax.plot([-1.0 * rs[0] * 1.2, rs[0] * 4.4], [-1.0 * rs[1] * 1.2, rs[1] * 4.4],
            color=lm.ACCENT, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(1.95, 3.5, "row space", color=lm.ACCENT, fontsize=7.5)
    for xs in ([-1.0, 3.0], [3.0, 1.0], [4.0, 0.5]):
        ax.plot(*xs, "o", color="#B8BEC6", ms=3.5, zorder=3)
        ax.plot([0, xs[0]], [0, xs[1]], color="#C9CED4", lw=0.8, zorder=1)
    arrow(ax, (0, 0), (1, 2), lm.CORAL, lw=1.8)
    right_angle(ax, np.array([1.0, 2.0]), [-1, -2], [2, -1], 0.28)
    ax.text(1.2, 1.2, r"$\mathbf{A}^{+}\mathbf{b} = (1, 2)$", color=lm.CORAL, fontsize=8, bbox=LBL)
    ax.text(0.3, -0.95, "other solutions are longer", color="#8A9099", fontsize=7)
    ax.set_title(r"(a) $\mathbf{A} = (1\ \ 2)$: too few equations", fontsize=8, loc="left")

    # (b) output side of the singular matrix
    A = np.array([[2.0, 4.0], [1.0, 2.0]])
    b = np.array([3.0, 4.0])
    u1 = np.array([2.0, 1.0]) / np.sqrt(5)
    p = (b @ u1) * u1
    ax = axes[1]
    lim = (-1.4, 5.4, -1.2, 4.6)
    base(ax, lim)
    ax.plot([-1.3 * u1[0] / u1[0], 5.3], [-1.3 * u1[1] / u1[0], 5.3 * u1[1] / u1[0]],
            color=lm.GOLD, lw=1.8, zorder=2)
    ax.text(1.2, 0.2, r"column space $C(\mathbf{A})$", color=lm.WARN, fontsize=7.5,
            ha="left", va="top", rotation=26.57, rotation_mode="anchor")
    arrow(ax, (0, 0), b, lm.INK, lw=1.4)
    ax.text(b[0] - 0.15, b[1] + 0.15, r"$\mathbf{b} = (3, 4)$", fontsize=8, ha="center")
    arrow(ax, (0, 0), p, lm.CORAL, lw=1.8, z=7)
    ax.plot([b[0], p[0]], [b[1], p[1]], color=lm.GRAY, lw=0.9, ls=(0, (3, 2)), zorder=3)
    right_angle(ax, p, b - p, -u1, 0.28)
    ax.text(p[0] + 0.1, p[1] - 0.75, r"$\mathbf{p} = (4, 2)$", color=lm.CORAL, fontsize=8)
    ax.text(3.65, 3.1, "unreachable\npart", color="#8A9099", fontsize=7, ha="left")
    ax.set_title(r"(b) outputs: project $\mathbf{b}$ onto $C(\mathbf{A})$", fontsize=8, loc="left")

    # (c) input side
    ax = axes[2]
    lim = (-2.4, 3.4, -1.3, 3.0)
    base(ax, lim)
    v1 = np.array([1.0, 2.0]) / np.sqrt(5)
    nul = np.array([-2.0, 1.0]) / np.sqrt(5)
    xp = np.linalg.pinv(A) @ b
    assert np.allclose(xp, [0.4, 0.8])
    t = np.linspace(-4, 4, 2)
    sol = xp[None, :] + t[:, None] * nul[None, :]
    ax.plot(sol[:, 0], sol[:, 1], color=lm.GOLD, lw=1.8, zorder=2)
    ax.text(-2.3, 2.25, r"every $\mathbf{x}$ with" "\n" r"$\mathbf{A}\mathbf{x} = \mathbf{p}$",
            color=lm.WARN, fontsize=7.5)
    ax.plot([-1.2 * v1[0], 3.0 * v1[0]], [-1.2 * v1[1], 3.0 * v1[1]], color=lm.ACCENT, lw=0.9,
            ls=(0, (4, 2)), zorder=1)
    ax.text(1.5, 2.15, "row space\n" r"$C(\mathbf{A}^{\mathsf{T}})$", color=lm.ACCENT, fontsize=7.5)
    ax.plot([-2.3 * nul[0], 2.6 * nul[0]], [-2.3 * nul[1], 2.6 * nul[1]], color=lm.PURPLE, lw=0.9,
            ls=(0, (1, 1.5)), zorder=1)
    ax.text(2.0, -0.82, "null space\n" r"$N(\mathbf{A})$", color=lm.PURPLE, fontsize=7.5, va="top")
    arrow(ax, (0, 0), xp, lm.CORAL, lw=1.8, hw=0.15, hl=0.3)
    right_angle(ax, xp, nul, -v1, 0.22)
    ax.text(xp[0] + 0.25, xp[1] - 0.12, r"$\mathbf{x}^{+} = (0.4, 0.8)$", color=lm.CORAL, fontsize=8,
            bbox=LBL, zorder=8)
    ax.set_title(r"(c) inputs: pick the shortest", fontsize=8, loc="left")
    lm.save(fig, __file__, "ch06_pinv")


if __name__ == "__main__":
    fig_pinv()
