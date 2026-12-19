"""Chapter 4: least squares, as squares, as a projection, and as a bowl.

Produces
  ch04_squares.pdf     the spring data with the least-squares line (residual squares drawn)
                       and a worse line (bigger squares)
  ch04_projection.pdf  three points and their best line, next to the same problem in R^3:
                       b projected onto the plane spanned by the columns of A
  ch04_bowl.pdf        the sum of squared errors as a function of (intercept, slope)

The spring measurements are SYNTHETIC (length = 10 + 1.5*load + Gaussian noise, seed 4,
rounded to 0.1 cm); they are hard-coded so the chapter's numbers can be checked by hand.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

lm.setup(accent="1A5276")
LB = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.6)

T = np.arange(8.0)                                           # load (kg)
Y = np.array([9.5, 11.4, 14.2, 15.0, 14.9, 17.5, 18.6, 20.6])  # length (cm)
A = np.column_stack([np.ones_like(T), T])
XHAT = np.linalg.solve(A.T @ A, A.T @ Y)                     # (151/15, 247/168)
assert np.allclose(XHAT, [151 / 15, 247 / 168])
WORSE = np.array([8.5, 1.9])


def sse(x):
    r = Y - A @ x
    return float(r @ r)


# ------------------------------------------------------------------
def fig_squares():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75), sharey=True)
    fig.subplots_adjust(wspace=0.08, left=0.075, right=0.995, top=0.9, bottom=0.15)
    xl, yl = (-0.6, 7.9), (7.6, 22.4)
    for ax, x, title, col in [(axs[0], XHAT, "(a) the least-squares line", lm.ACCENT),
                              (axs[1], WORSE, "(b) a worse line", lm.CORAL)]:
        ax.set_xlim(*xl); ax.set_ylim(*yl)
        # convert a y-length into the x-length that looks equal on paper
        bb = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        k = ((xl[1] - xl[0]) / bb.width) / ((yl[1] - yl[0]) / bb.height)
        tt = np.linspace(xl[0], xl[1], 2)
        ax.plot(tt, x[0] + x[1] * tt, color=col, lw=2.0, zorder=3)
        pred = A @ x
        for ti, yi, pi in zip(T, Y, pred):
            e = yi - pi
            ax.add_patch(Rectangle((ti, min(yi, pi)), abs(e) * k, abs(e),
                                   facecolor=col, alpha=0.22, edgecolor=col, lw=0.6,
                                   zorder=2))
            ax.plot([ti, ti], [yi, pi], color=col, lw=0.9, zorder=3)
        ax.plot(T, Y, "o", ms=5, color=lm.INK, mec="white", mew=0.7, zorder=5)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("load $t$ (kg)")
        ax.set_xticks(range(0, 8))
        ax.text(7.7, 8.2, "total area of the squares\n$= %.2f$ cm$^2$" % sse(x),
                ha="right", va="bottom", fontsize=8.5, color=col, bbox=LB)
        lab = (r"$\hat y = %.2f + %.2f\,t$" % (x[0], x[1]))
        ax.text(0.0, 20.9, lab, fontsize=8.5, color=col, bbox=LB)
    axs[0].set_ylabel("spring length $y$ (cm)")
    lm.save(fig, __file__, "ch04_squares")


# ------------------------------------------------------------------
def fig_projection():
    t3 = np.array([0.0, 1.0, 2.0])
    b = np.array([1.0, 3.0, 2.0])
    A3 = np.column_stack([np.ones(3), t3])
    xh = np.linalg.solve(A3.T @ A3, A3.T @ b)
    p = A3 @ xh
    e = b - p
    assert np.allclose(xh, [1.5, 0.5]) and np.allclose(A3.T @ e, 0)

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.5))
    # (a) data view
    ax = fig.add_axes([0.07, 0.16, 0.33, 0.73])
    tt = np.linspace(-0.4, 2.4, 2)
    ax.plot(tt, xh[0] + xh[1] * tt, color=lm.ACCENT, lw=2.0, zorder=3)
    for ti, bi, pi, ei, lab in zip(t3, b, p, e, ["e_1", "e_2", "e_3"]):
        ax.plot([ti, ti], [bi, pi], color=lm.CORAL, lw=1.6, zorder=4)
        ax.plot(ti, pi, "o", ms=4.5, color=lm.ACCENT, mfc="white", mew=1.2, zorder=5)
        ax.text(ti + 0.08, (bi + pi) / 2, r"$%s=%+.1f$" % (lab, ei), color=lm.CORAL,
                fontsize=8.2, va="center")
    ax.plot(t3, b, "o", ms=6, color=lm.INK, mec="white", mew=0.7, zorder=6)
    ax.set_xlim(-0.4, 2.6); ax.set_ylim(0.4, 3.4)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([1, 2, 3])
    ax.set_xlabel("$t$"); ax.set_ylabel("$y$")
    ax.text(-0.3, 3.25, r"$\hat y = 1.5 + 0.5\,t$", color=lm.ACCENT, fontsize=8.5, va="top")
    ax.set_title("(a) three points, one best line", loc="left", fontsize=9, x=-0.15)

    # (b) the same problem in R^3, drawn in a rotated orthonormal frame (a rigid motion,
    # so lengths and right angles are exact) in which the column space is horizontal.
    ax = fig.add_axes([0.42, -0.2, 0.58, 1.3], projection="3d")
    a1, a2 = A3[:, 0], A3[:, 1]
    u1 = a1 / np.linalg.norm(a1)
    u2 = a2 - (a2 @ u1) * u1; u2 /= np.linalg.norm(u2)
    u3 = e / np.linalg.norm(e)                       # normal to the plane, towards b
    assert abs(u3 @ u1) < 1e-12 and abs(u3 @ u2) < 1e-12
    Q = np.vstack([u1, u2, u3])                      # rows: new axes
    R = lambda v: Q @ v
    A1, A2, B, P, E = R(a1), R(a2), R(b), R(p), R(e)
    corners = np.array([R(u * a1 + v * a2) for u, v in [(-0.3, -0.5), (2.2, -0.5),
                                                          (2.2, 1.3), (-0.3, 1.3)]])
    ax.add_collection3d(Poly3DCollection([corners], facecolor=lm.GOLD, alpha=0.2,
                                         edgecolor=lm.GOLD, linewidths=0.8))
    for uu in np.arange(0, 2.01, 0.5):
        q = np.array([R(uu * a1 + v * a2) for v in (-0.5, 1.3)])
        ax.plot(*q.T, color=lm.GOLD, lw=0.4, alpha=0.7)
    for v in np.arange(-0.5, 1.31, 0.5):
        q = np.array([R(uu * a1 + v * a2) for uu in (-0.3, 2.2)])
        ax.plot(*q.T, color=lm.GOLD, lw=0.4, alpha=0.7)
    O = np.zeros(3)
    def q3(start, vec, color, lw=1.8, ratio=0.08):
        ax.quiver(*start, *vec, color=color, lw=lw, arrow_length_ratio=ratio)
    q3(O, A1, lm.CORAL, ratio=0.15)
    q3(O, A2, lm.GREEN, ratio=0.15)
    q3(O, B, lm.INK, lw=2.0, ratio=0.07)
    q3(O, P, lm.ACCENT, lw=2.0, ratio=0.07)
    q3(P, E, lm.CORAL, lw=1.6, ratio=0.2)
    ax.plot(*np.array([P, B]).T, color=lm.CORAL, lw=0.6, ls=(0, (2, 2)))
    up = P / np.linalg.norm(P); sz = 0.2
    sq = np.array([P - sz * up, P - sz * up + sz * np.array([0, 0, 1]), P + sz * np.array([0, 0, 1])])
    ax.plot(*sq.T, color=lm.CORAL, lw=0.8)
    ax.text(*(B + np.array([0.0, 0.0, 0.15])), r"$\mathbf{b}=(1,3,2)^{\mathsf{T}}$",
            fontsize=9, color=lm.INK, ha="center")
    ax.text(*(P + np.array([0.25, -0.1, -0.3])), r"$\mathbf{p}=\mathbf{A}\hat{\mathbf{x}}$",
            fontsize=9, color=lm.ACCENT)
    ax.text(*(P + E / 2 + np.array([0.12, 0.0, 0.0])), r"$\mathbf{e}$", fontsize=10,
            color=lm.CORAL)
    ax.text(*(A1 + np.array([0.1, -0.1, -0.25])), r"$\mathbf{a}_1$", fontsize=9,
            color=lm.CORAL)
    ax.text(*(A2 + np.array([0.3, -0.15, -0.12])), r"$\mathbf{a}_2$", fontsize=9,
            color=lm.GREEN)
    ax.text(*R(1.9 * a1 - 0.6 * a2), "column space of $\\mathbf{A}$", fontsize=8,
            color=lm.WARN, ha="center")
    lo = corners.min(0); hi = corners.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(-0.2, 1.4)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], 1.6), zoom=1.6)
    ax.view_init(elev=30, azim=-65)
    ax.set_axis_off()
    fig.text(0.47, 0.975, r"(b) the same problem in $\mathbb{R}^3$: project $\mathbf{b}$ "
             r"onto the plane", fontsize=9, va="top")
    # the 3-D axes box is mostly empty; save the figure at its exact size instead of
    # letting the tight bounding box include that empty box
    plt.rcParams["savefig.bbox"] = None
    lm.save(fig, __file__, "ch04_projection")
    plt.rcParams["savefig.bbox"] = "tight"


# ------------------------------------------------------------------
def fig_bowl():
    fig, ax = lm.figure("text", aspect=0.6)
    cs = np.linspace(7.0, 13.0, 301)
    ms = np.linspace(0.95, 2.05, 301)
    Cg, Mg = np.meshgrid(cs, ms)
    R = Y[None, None, :] - (Cg[..., None] + Mg[..., None] * T[None, None, :])
    S = (R ** 2).sum(-1)
    smin = sse(XHAT)
    levels = smin + np.array([0.25, 1, 2.5, 5, 10, 20, 40, 80])
    ax.contourf(Cg, Mg, S, levels=np.concatenate([[0], levels, [S.max()]]),
                cmap=lm.cmap(), alpha=0.9)
    cl = ax.contour(Cg, Mg, S, levels=levels, colors="white", linewidths=0.6)
    ax.clabel(cl, fmt=lambda v: "%.1f" % v, fontsize=7, inline_spacing=2)
    ax.plot(*XHAT, marker="*", ms=12, color=lm.GOLD, mec=lm.INK, mew=0.6, zorder=6)
    ax.plot(*WORSE, "o", ms=6, color=lm.CORAL, mec="white", mew=0.7, zorder=6)
    ax.plot(10.0, 1.5, "s", ms=5, color=lm.GREEN, mec="white", mew=0.6, zorder=6)
    lm.annotate(ax, "least squares $\\hat{\\mathbf{x}}$\nSSE $= %.2f$" % smin, xy=XHAT,
                xytext=(11.3, 1.85), color=lm.INK)
    lm.annotate(ax, "worse line\nSSE $= %.2f$" % sse(WORSE), xy=WORSE,
                xytext=(7.3, 1.35), color=lm.CORAL)
    lm.annotate(ax, "the true spring\n(10, 1.5): SSE $= %.2f$" % sse(np.array([10, 1.5])),
                xy=(10.0, 1.5), xytext=(10.9, 1.13), color="#1F6E3A")
    ax.set_xlabel("intercept $c$ (cm)")
    ax.set_ylabel("slope $m$ (cm per kg)")
    lm.save(fig, __file__, "ch04_bowl")


if __name__ == "__main__":
    fig_squares()
    fig_projection()
    fig_bowl()
