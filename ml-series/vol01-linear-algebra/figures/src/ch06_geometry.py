"""Chapter 6: the geometry of the SVD.

Produces
  ch06_circle_ellipse.pdf  Chapter 5's A turns the unit circle into an ellipse;
                           one perpendicular pair (v1, v2) lands on the ellipse's
                           perpendicular axes; f(theta) shows such a pair exists.
  ch06_rss.pdf             M = U Sigma V^T as rotate, stretch, rotate (4 panels).
Running examples: A = [[1.5, 0.5], [1, 1]] (from Chapter 5) and
M = [[3, 0], [4, 5]] with sigma = 3*sqrt(5), sqrt(5); v1 = (1,1)/sqrt2,
v2 = (-1,1)/sqrt2; u1 = (1,3)/sqrt10, u2 = (-3,1)/sqrt10. All computed.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

lm.setup(accent="1A5276")

FAINT = "#D5D9DE"
GRIDC = "#9DB4C8"
ELL_FILL = "#FBEFD5"
ELL_EDGE = lm.GOLD
C1, C2 = lm.CORAL, lm.GREEN          # first / second singular direction
EIG = lm.PURPLE
LBL = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.5)
GREY_PAIRS = [75, -30]   # two perpendicular pairs (theta, theta + 90 deg) that do NOT stay perpendicular
F_SHAPE = 0.42 * np.array([[0.25, 0.2], [0.55, 0.2], [0.55, 0.8], [1.05, 0.8],
                           [1.05, 1.08], [0.55, 1.08], [0.55, 1.42], [1.2, 1.42],
                           [1.2, 1.7], [0.25, 1.7]])


def arrow(ax, start, end, color, lw=1.8, ls="-", alpha=1.0, z=6, hw=0.2, hl=0.4):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, ls=ls, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def frame(ax, lim):
    if np.isscalar(lim):
        lim = (-lim, lim, -lim, lim)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.set_axis_off()


def faint_axes(ax, r):
    ax.plot([-r, r], [0, 0], color=FAINT, lw=0.8, zorder=0)
    ax.plot([0, 0], [-r, r], color=FAINT, lw=0.8, zorder=0)


def mapped_grid(ax, Mx, n=4, step=1.0, color=GRIDC, lw=0.45, z=1, alpha=0.8):
    t = np.array([-n * step, n * step])
    for k in range(-n, n + 1):
        for pts in (np.column_stack([np.full(2, k * step), t]),
                    np.column_stack([t, np.full(2, k * step)])):
            q = pts @ Mx.T
            ax.plot(q[:, 0], q[:, 1], color=color, lw=lw * (1.8 if k == 0 else 1),
                    zorder=z, alpha=alpha)


def circle_pts(n=400):
    t = np.linspace(0, 2 * np.pi, n)
    return np.vstack([np.cos(t), np.sin(t)])


# ---------------------------------------------------------------------------
def fig_circle_ellipse():
    A = np.array([[1.5, 0.5], [1.0, 1.0]])
    U, s, Vt = np.linalg.svd(A)
    # choose signs so v1 points into the first quadrant, then u_i = A v_i / s_i
    V = Vt.T.copy()
    if V[0, 0] < 0:
        V[:, 0] *= -1          # v1 into the first quadrant
    if V[1, 1] < 0:
        V[:, 1] *= -1          # v2 into the upper half-plane
    U = A @ V / s
    th1 = np.degrees(np.arctan2(V[1, 0], V[0, 0]))

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.35], wspace=0.22,
                          left=0.0, right=0.99, bottom=0.17, top=0.9)
    ax0, ax1, ax2 = (fig.add_subplot(gs[i]) for i in range(3))

    # (a) input side
    c = circle_pts()
    ax0.fill(c[0], c[1], color="#EEF2F6", zorder=0)
    ax0.plot(c[0], c[1], color=lm.GRAY, lw=0.9)
    faint_axes(ax0, 1.45)
    # a few faint perpendicular pairs
    for ang in GREY_PAIRS:
        a = np.radians(ang)
        for d in (a, a + np.pi / 2):
            arrow(ax0, (0, 0), (np.cos(d), np.sin(d)), "#B8BEC6", lw=1.0, hw=0.13, hl=0.28)
    arrow(ax0, (0, 0), V[:, 0], C1)
    arrow(ax0, (0, 0), V[:, 1], C2)
    ax0.text(*(V[:, 0] * 1.17 + [0.02, -0.08]), r"$\mathbf{v}_1$", color=C1, fontsize=10)
    ax0.text(*(V[:, 1] * 1.2 + [-0.12, 0]), r"$\mathbf{v}_2$", color=C2, fontsize=10)
    ax0.plot(*(0.13 * (V[:, 0] + V[:, 1])), alpha=0)  # spacer
    sq = 0.12 * np.array([V[:, 0], V[:, 0] + V[:, 1], V[:, 1]])
    ax0.plot(sq[:, 0], sq[:, 1], color=lm.INK, lw=0.6)
    frame(ax0, 1.45)
    ax0.set_title("(a) inputs: the unit circle", fontsize=8.5, loc="left")

    # (b) output side
    e = A @ c
    ax1.fill(e[0], e[1], color=ELL_FILL, zorder=0)
    ax1.plot(e[0], e[1], color=ELL_EDGE, lw=1.1)
    faint_axes(ax1, 2.3)
    w, val = np.linalg.eig(A)
    for vec in np.real(val).T:
        vec = vec / np.linalg.norm(vec)
        ax1.plot([-2.4 * vec[0], 2.4 * vec[0]], [-2.4 * vec[1], 2.4 * vec[1]],
                 color=EIG, lw=0.9, ls=(0, (4, 2)), zorder=1, alpha=0.8)
    for ang in GREY_PAIRS:
        a = np.radians(ang)
        for d in (a, a + np.pi / 2):
            arrow(ax1, (0, 0), A @ [np.cos(d), np.sin(d)], "#B8BEC6", lw=1.0, hw=0.13, hl=0.28)
    arrow(ax1, (0, 0), s[0] * U[:, 0], C1)
    arrow(ax1, (0, 0), s[1] * U[:, 1], C2)
    ax1.text(*(s[0] * U[:, 0] + [0.08, -0.1]), r"$\sigma_1\mathbf{u}_1$", color=C1, fontsize=10)
    ax1.text(*(s[1] * U[:, 1] + [-0.85, 0.05]), r"$\sigma_2\mathbf{u}_2$", color=C2, fontsize=10)
    sq = 0.15 * np.array([U[:, 0], U[:, 0] + U[:, 1], U[:, 1]])
    ax1.plot(sq[:, 0], sq[:, 1], color=lm.INK, lw=0.6)
    ax1.text(0.97, -1.2, "grey pairs:\nno longer\nperpendicular", color="#8A9099",
             fontsize=7, va="top")
    frame(ax1, 2.3)
    ax1.set_title(r"(b) outputs: $\mathbf{A}$ applied", fontsize=8.5, loc="left")

    # (c) f(theta)
    th = np.linspace(0, 180, 721)
    tr = np.radians(th)
    x = np.vstack([np.cos(tr), np.sin(tr)])
    y = np.vstack([-np.sin(tr), np.cos(tr)])
    f = np.sum((A @ x) * (A @ y), axis=0)
    ax2.axhline(0, color=FAINT, lw=0.8)
    ax2.plot(th, f, color=lm.ACCENT, lw=1.6)
    for z0 in (th1 % 180, (th1 + 90) % 180):
        ax2.plot([z0], [0], "o", color=C1 if abs(z0 - th1 % 180) < 1e-6 else C2,
                 ms=5, zorder=5)
    ax2.annotate(r"$\theta\approx 30^\circ$: the pair $\mathbf{v}_1,\mathbf{v}_2$",
                 xy=(th1, 0), xytext=(42, 1.45), fontsize=7.5, color=lm.INK,
                 arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7,
                                 shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0.2"))
    ax2.annotate("same pair,\nroles swapped", xy=(th1 + 90, 0), xytext=(133, -1.35),
                 fontsize=7.5, color=lm.INK,
                 arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7,
                                 shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0.25"))
    ax2.set_xlim(0, 180); ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
    ax2.set_xlabel(r"angle $\theta$ of the first arrow of the pair", fontsize=8)
    ax2.set_ylabel(r"$(\mathbf{A}\mathbf{x})\cdot(\mathbf{A}\mathbf{y})$", fontsize=8)
    ax2.set_ylim(-2.1, 2.1)
    ax2.set_title("(c) dot product of the images", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_circle_ellipse")


# ---------------------------------------------------------------------------
def fig_rss():
    M = np.array([[3.0, 0.0], [4.0, 5.0]])
    s = np.array([3 * np.sqrt(5), np.sqrt(5)])
    V = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    U = np.array([[1.0, -3.0], [3.0, 1.0]]) / np.sqrt(10)
    S = np.diag(s)
    assert np.allclose(U @ S @ V.T, M)
    stages = [np.eye(2), V.T, S @ V.T, M]
    titles = [r"(a) start", r"(b) after $\mathbf{V}\!^{\mathsf{T}}$: rotate $-45^\circ$",
              r"(c) after $\mathbf{\Sigma}$: stretch", r"(d) after $\mathbf{U}$: rotate $71.6^\circ$"]
    lims = [(-1.5, 1.5, -1.5, 1.5), (-1.5, 1.5, -1.5, 1.5), (-7.2, 7.2, -7.2, 7.2),
            (-7.2, 7.2, -7.2, 7.2)]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.86, wspace=0.06)
    c = circle_pts()
    for ax, T, ttl, lim in zip(axes, stages, titles, lims):
        big = lim[1] > 3
        mapped_grid(ax, T, n=6, step=0.5, alpha=0.4)
        e = T @ c
        ax.fill(e[0], e[1], color=ELL_FILL if big else "#EEF2F6", zorder=2, alpha=0.9)
        ax.plot(e[0], e[1], color=ELL_EDGE if big else lm.GRAY, lw=1.0, zorder=3)
        F = F_SHAPE @ T.T
        ax.add_patch(Polygon(F, closed=True, fc=lm.BLUE, ec="white", lw=0.5, alpha=0.85, zorder=4))
        hw, hl = (0.17, 0.34)
        a1, a2 = T @ V[:, 0], T @ V[:, 1]
        arrow(ax, (0, 0), a1, C1, hw=hw, hl=hl)
        arrow(ax, (0, 0), a2, C2, hw=hw, hl=hl)
        frame(ax, lim)
        ax.set_title(ttl, fontsize=8, loc="left")
    # labels
    k = 1.5 / 7.2
    axes[0].text(0.78, 0.83, r"$\mathbf{v}_1$", color=C1, fontsize=9)
    axes[0].text(-1.08, 0.78, r"$\mathbf{v}_2$", color=C2, fontsize=9)
    axes[1].text(1.03, 0.08, r"$\mathbf{e}_1$", color=C1, fontsize=9)
    axes[1].text(0.08, 1.05, r"$\mathbf{e}_2$", color=C2, fontsize=9)
    axes[2].text(4.6, -1.35, r"$\sigma_1\mathbf{e}_1$", color=C1, fontsize=9, bbox=LBL, zorder=9)
    axes[2].text(-2.9, 2.75, r"$\sigma_2\mathbf{e}_2$", color=C2, fontsize=9, bbox=LBL, zorder=9)
    axes[3].text(3.0, 5.4, r"$\sigma_1\mathbf{u}_1$", color=C1, fontsize=9, bbox=LBL, zorder=9)
    axes[3].text(-6.6, 1.3, r"$\sigma_2\mathbf{u}_2$", color=C2, fontsize=9, bbox=LBL, zorder=9)
    lm.save(fig, __file__, "ch06_rss")


if __name__ == "__main__":
    fig_circle_ellipse()
    fig_rss()
