"""Chapter 7: the geometry of PCA.

Produces
  ch07_camera.pdf      a 3-D cloud (three clusters lying near a tilted plane)
                       and its shadows on three different "walls"
  ch07_shadows.pdf     a 2-D cloud and its shadows on four lines through the
                       mean: spread of the shadows vs. leftover distance
  ch07_tradeoff.pdf    captured variance and leftover error as the line turns;
                       they always add up to the same total
  ch07_plane.pdf       a 3-D cloud, its best-fitting plane and the residuals
  ch07_regression.pdf  least squares (vertical gaps) vs. the first principal
                       component (perpendicular gaps) on the same data
  ch07_whitening.pdf   centre -> rotate -> rescale: whitening in three panels
  ch07_centering.pdf   (margin) why the data must be centred first
All data are synthetic (seeded NumPy random numbers). The 2-D cloud of
ch07_shadows / ch07_tradeoff / ch07_whitening is adjusted so that its
covariance matrix is exactly [[5, 2], [2, 2]] (the matrix of Chapter 5).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

lm.setup(accent="1A5276")
LBL = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=0.8)
C0 = np.array([[5.0, 2.0], [2.0, 2.0]])


def arrow(ax, start, end, color, lw=1.6, z=6, hw=0.18, hl=0.36):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def exact_cloud(n, C, seed):
    """n centred points whose covariance (divide by n) is exactly C."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 2))
    Z -= Z.mean(axis=0)
    # whiten the sample exactly, then colour it with C
    S = Z.T @ Z / n
    w, V = np.linalg.eigh(S)
    Z = Z @ V @ np.diag(w ** -0.5) @ V.T
    w, V = np.linalg.eigh(C)
    return Z @ (V @ np.diag(np.sqrt(w)) @ V.T).T


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------------------
def fig_camera():
    rng = np.random.default_rng(3)
    # three clusters in a plane (coordinates a, b), thin in the third direction
    centres = np.array([[-2.6, -1.0], [2.4, -1.4], [0.2, 2.2]])
    cols = [lm.BLUE, lm.CORAL, lm.GREEN]
    pts, lab = [], []
    for j, c in enumerate(centres):
        ab = c + rng.standard_normal((90, 2)) * [0.75, 0.6]
        h = rng.standard_normal(90) * 0.18
        pts.append(np.column_stack([ab, h])); lab += [j] * 90
    P = np.vstack(pts); lab = np.array(lab)
    # tilt the plane: rotate by a fixed orthogonal matrix
    def rot(ax_, t):
        c, s = np.cos(t), np.sin(t)
        if ax_ == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if ax_ == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R = rot("z", 0.5) @ rot("x", 1.0) @ rot("y", 0.35)
    X = P @ R.T
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / len(X)
    lam, Q = np.linalg.eigh(C)
    lam, Q = lam[::-1], Q[:, ::-1]
    tot = lam.sum()
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.2))
    ax3 = fig.add_axes([-0.02, 0.0, 0.32, 0.86], projection="3d")
    ax3.scatter(Xc[:, 0], Xc[:, 1], Xc[:, 2], c=[cols[l] for l in lab], s=3, depthshade=False,
                alpha=0.8, lw=0)
    ax3.view_init(elev=24, azim=-133)
    ax3.set_box_aspect((1, 1, 0.9))
    for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a.set_ticklabels([]); a.pane.set_facecolor("#F6F4EF"); a.pane.set_edgecolor("#DDDDDD")
        a.line.set_color("#CCCCCC")
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
    fig.text(0.01, 0.95, "(a) the cloud in 3-D", fontsize=8.5)
    # three walls: worst (q2,q3), a random one, best (q1,q2)
    rr = np.random.default_rng(11)
    M = np.linalg.qr(rr.standard_normal((3, 2)))[0]
    walls = [("(b) the worst wall", Q[:, [1, 2]]), ("(c) a random wall", M),
             ("(d) the best wall (PCA)", Q[:, [0, 1]])]
    lim = 5.0
    for j, (ttl, B) in enumerate(walls):
        ax = fig.add_axes([0.31 + j * 0.235, 0.13, 0.21, 0.74])
        Zs = Xc @ B
        ax.scatter(Zs[:, 0], Zs[:, 1], c=[cols[l] for l in lab], s=3, lw=0, alpha=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_facecolor("#F6F4EF")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CCCCCC"); sp.set_visible(True); sp.set_linewidth(0.6)
        cap = np.trace(B.T @ C @ B) / tot
        fig.text(0.31 + j * 0.235, 0.95, ttl, fontsize=8.5)
        ax.text(0.5, -0.06, f"keeps {100*cap:.1f}% of the spread", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.8)
    print("camera eigenvalues", lam, "fractions", lam / tot)
    with plt.rc_context({"savefig.bbox": "standard"}):
        lm.save(fig, __file__, "ch07_camera")


# ---------------------------------------------------------------------------
def fig_shadows():
    X = exact_cloud(40, C0, seed=21)
    angles = [0.0, np.degrees(np.arctan2(1, 2)), 65.0, np.degrees(np.arctan2(1, 2)) + 90]
    names = ["(a)", "(b)", "(c)", "(d)"]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95))
    plt.subplots_adjust(left=0.005, right=0.995, bottom=0.14, top=0.9, wspace=0.05)
    lim = 6.6                       # every point and every shadow stays inside the panel
    for ax, th, nm in zip(axes, angles, names):
        t = np.radians(th)
        u = np.array([np.cos(t), np.sin(t)])
        z = X @ u
        proj = np.outer(z, u)
        ax.plot([-lim * 1.4 * u[0], lim * 1.4 * u[0]], [-lim * 1.4 * u[1], lim * 1.4 * u[1]],
                color=lm.ACCENT, lw=1.3, zorder=2)
        for p, q in zip(X, proj):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=lm.CORAL, lw=0.6, alpha=0.6, zorder=1)
        ax.scatter(X[:, 0], X[:, 1], s=7, color=lm.INK, lw=0, zorder=3, alpha=0.85)
        ax.scatter(proj[:, 0], proj[:, 1], s=9, color=lm.ACCENT, lw=0, zorder=4)
        var = np.mean(z ** 2)
        res = np.mean(np.sum((X - proj) ** 2, axis=1))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim * 0.8, lim * 0.8); ax.set_aspect("equal")
        assert np.abs(X).max(0)[0] < lim and np.abs(np.r_[X, proj]).max(0)[1] < lim * 0.8
        clean(ax)
        ax.set_title(f"{nm} $\\theta = {th:.1f}^\\circ$", fontsize=8.5, loc="left", pad=2)
        ax.text(0.5, -0.02, f"spread {var:.2f}  +  leftover {res:.2f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.6)
        print(f"angle {th:.2f}: var {var:.4f} res {res:.4f} sum {var+res:.4f}")
    lm.save(fig, __file__, "ch07_shadows")


def fig_tradeoff():
    th = np.linspace(0, 180, 721)
    t = np.radians(th)
    cap = 5 * np.cos(t) ** 2 + 4 * np.cos(t) * np.sin(t) + 2 * np.sin(t) ** 2
    fig, ax = lm.figure("text", aspect=0.5)
    ax.fill_between(th, 0, cap, color=lm.ACCENT, alpha=0.12, lw=0)
    ax.fill_between(th, cap, 7, color=lm.CORAL, alpha=0.12, lw=0)
    ax.plot(th, cap, color=lm.ACCENT, lw=1.8)
    ax.axhline(7, color=lm.GRAY, lw=0.9, ls=(0, (4, 2)))
    best = np.degrees(np.arctan2(1, 2))
    ax.plot([best], [6], "o", color=lm.ACCENT, ms=4.5, zorder=5)
    ax.plot([best + 90], [1], "o", color=lm.CORAL, ms=4.5, zorder=5)
    ax.text(42, 1.9, "spread of the shadows\n$\\mathbf{u}^{\\mathsf{T}}\\mathbf{C}\\,\\mathbf{u}$",
            color=lm.ACCENT, fontsize=8.5, ha="center")
    ax.text(140, 4.3, "leftover\n(mean squared\ndistance to the line)", color=lm.CORAL,
            fontsize=8.5, ha="center")
    ax.text(178, 7.12, "total variance $= 5 + 2 = 7$", color=lm.GRAY, fontsize=8, ha="right",
            va="bottom")
    lm.annotate(ax, "best: $\\lambda_1 = 6$ at $26.6^\\circ$", (best, 6), (44, 6.35), color=lm.ACCENT)
    lm.annotate(ax, "worst: $\\lambda_2 = 1$ at $116.6^\\circ$", (best + 90, 1), (102, 0.32),
                color=lm.CORAL, ha="right")
    for a in (0, 65):
        v = np.interp(a, th, cap)
        ax.plot([a], [v], "o", color=lm.INK, ms=2.8, zorder=5)
    ax.set_xlim(0, 180); ax.set_ylim(0, 8)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xticklabels(["$0^\\circ$", "$45^\\circ$", "$90^\\circ$", "$135^\\circ$", "$180^\\circ$"])
    ax.set_xlabel("angle $\\theta$ of the line")
    ax.set_ylabel("variance")
    lm.save(fig, __file__, "ch07_tradeoff")


# ---------------------------------------------------------------------------
def fig_plane():
    rng = np.random.default_rng(8)
    n = 70
    ab = rng.standard_normal((n, 2)) * [2.2, 1.2]
    h = rng.standard_normal(n) * 0.45
    P = np.column_stack([ab, h])
    t1, t2 = 0.55, -0.6
    Rx = np.array([[1, 0, 0], [0, np.cos(t1), -np.sin(t1)], [0, np.sin(t1), np.cos(t1)]])
    Rz = np.array([[np.cos(t2), -np.sin(t2), 0], [np.sin(t2), np.cos(t2), 0], [0, 0, 1]])
    X = P @ (Rz @ Rx).T
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / n
    lam, Q = np.linalg.eigh(C)
    lam, Q = lam[::-1], Q[:, ::-1]
    B = Q[:, :2]
    Xh = Xc @ B @ B.T
    side = (Xc - Xh) @ Q[:, 2]
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.6))
    ax = fig.add_axes([-0.2, -0.32, 1.4, 1.6], projection="3d")
    # plane patch
    s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [4.7, 3.0]
    corners = s @ B.T
    ax.add_collection3d(Poly3DCollection([corners], facecolor=lm.ACCENT, alpha=0.10,
                                         edgecolor=lm.ACCENT, lw=0.6))
    # points below the plane first, then sticks, then the plane-side points
    order = np.argsort(side)
    for i in order:
        p, q = Xc[i], Xh[i]
        col = lm.CORAL
        ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], color=col, lw=0.8, alpha=0.8)
    ax.scatter(Xh[:, 0], Xh[:, 1], Xh[:, 2], color=lm.ACCENT, s=6, depthshade=False, lw=0)
    ax.scatter(Xc[:, 0], Xc[:, 1], Xc[:, 2], c=np.where(side > 0, lm.INK, "#7A7F87"), s=12,
               depthshade=False, lw=0)
    for j, col, nm in ((0, lm.ACCENT, "$\\mathbf{q}_1$"), (1, lm.ACCENT, "$\\mathbf{q}_2$"),
                       (2, lm.PURPLE, "$\\mathbf{q}_3$")):
        v = Q[:, j] * (2 * np.sqrt(lam[j]) if j < 2 else 2.2)
        ax.quiver(0, 0, 0, *v, color=col, lw=1.6, arrow_length_ratio=0.12)
        ax.text(*(v * (1.32 if j < 2 else 1.22)), nm, color=col, fontsize=10.5, ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.5))
    ax.view_init(elev=14, azim=-72)
    ax.set_box_aspect((1, 1, 0.75))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_alpha(0.0); a.line.set_alpha(0.0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    lim = 3.7
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim * 0.75, lim * 0.75)
    print("plane eigenvalues", lam, "error", np.mean(np.sum((Xc - Xh) ** 2, 1)))
    with plt.rc_context({"savefig.bbox": "standard"}):
        lm.save(fig, __file__, "ch07_plane")


# ---------------------------------------------------------------------------
def fig_regression():
    rng = np.random.default_rng(14)
    n = 36
    x = rng.uniform(-3, 3, n)
    y = 0.8 * x + rng.standard_normal(n) * 0.9
    x += rng.standard_normal(n) * 0.6
    X = np.column_stack([x, y])
    m = X.mean(axis=0)
    Xc = X - m
    # least squares y = a + b x
    b = np.sum(Xc[:, 0] * Xc[:, 1]) / np.sum(Xc[:, 0] ** 2)
    C = Xc.T @ Xc / n
    lam, Q = np.linalg.eigh(C)
    q1 = Q[:, -1] * np.sign(Q[0, -1])
    slope_pca = q1[1] / q1[0]
    bxy = np.sum(Xc[:, 0] * Xc[:, 1]) / np.sum(Xc[:, 1] ** 2)   # x on y
    print(f"slopes: y-on-x {b:.3f}, PCA {slope_pca:.3f}, x-on-y (as dy/dx) {1/bxy:.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6), sharey=True)
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.9, wspace=0.04)
    xs = np.array([-4.6, 4.6])
    for k, ax in enumerate(axes):
        if k == 0:
            yhat = m[1] + b * (x - m[0])
            for xi, yi, yh in zip(x, y, yhat):
                ax.plot([xi, xi], [yi, yh], color=lm.CORAL, lw=0.8)
            ax.plot(xs, m[1] + b * (xs - m[0]), color=lm.GREEN, lw=1.7)
            ax.plot(xs, m[1] + slope_pca * (xs - m[0]), color=lm.ACCENT, lw=1.0, ls=(0, (4, 2)),
                    alpha=0.7)
            ax.set_title("(a) least squares: vertical gaps", fontsize=8.5, loc="left")
            ax.text(4.5, m[1] + b * (4.5 - m[0]) - 1.6, f"slope {b:.2f}", color=lm.GREEN,
                    fontsize=8, ha="right", va="top")
        else:
            proj = m + np.outer(Xc @ q1, q1)
            for p, q in zip(X, proj):
                ax.plot([p[0], q[0]], [p[1], q[1]], color=lm.CORAL, lw=0.8)
            ax.plot(xs, m[1] + slope_pca * (xs - m[0]), color=lm.ACCENT, lw=1.7)
            ax.plot(xs, m[1] + b * (xs - m[0]), color=lm.GREEN, lw=1.0, ls=(0, (4, 2)), alpha=0.7)
            ax.set_title("(b) first principal component: perpendicular gaps", fontsize=8.5,
                         loc="left")
            ax.text(4.5, m[1] + slope_pca * (4.5 - m[0]) + 0.25, f"slope {slope_pca:.2f}",
                    color=lm.ACCENT, fontsize=8, ha="right", va="bottom")
        ax.scatter(x, y, s=9, color=lm.INK, zorder=4, lw=0)
        ax.plot(*m, marker="+", color=lm.INK, ms=8, mew=1.2, zorder=5)
        ax.set_xlim(-4.7, 4.7); ax.set_ylim(-4.6, 4.6); ax.set_aspect("equal")
        clean(ax)
        ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    lm.save(fig, __file__, "ch07_regression")


# ---------------------------------------------------------------------------
def fig_whitening():
    X = exact_cloud(220, C0, seed=5)
    lam, Q = np.linalg.eigh(C0)
    lam, Q = lam[::-1], Q[:, ::-1]
    Q = Q * np.sign(Q[0])           # q1 = (2,1)/sqrt5, q2 = (-1,2)/sqrt5
    if Q[1, 1] < 0:
        Q[:, 1] *= -1
    Y = X @ Q                       # rotate:  y = Q^T x
    W = Y / np.sqrt(lam)            # rescale: z = Lambda^{-1/2} y
    # track three points
    targets = [Q[:, 0] * 1.5 * np.sqrt(6), Q[:, 1] * 1.5, -Q[:, 0] * np.sqrt(6) + Q[:, 1] * 1.0]
    pick = [int(np.argmin(np.sum((X - t) ** 2, 1))) for t in targets]
    pc = [lm.CORAL, lm.GREEN, lm.GOLD]
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.3))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.88, wspace=0.08)
    data = [(X, "(a) centred data"), (Y, "(b) rotate: $\\mathbf{y} = \\mathbf{Q}^{\\mathsf{T}}\\mathbf{x}$"),
            (W, "(c) rescale: $z_i = y_i/\\sqrt{\\lambda_i}$")]
    covs = [C0, np.diag(lam), np.eye(2)]
    lim = 6.0
    for k, (ax, (D, ttl), Cm) in enumerate(zip(axes, data, covs)):
        ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
        ax.scatter(D[:, 0], D[:, 1], s=4, color=lm.ACCENT, alpha=0.45, lw=0)
        w, V = np.linalg.eigh(Cm)
        ang = np.degrees(np.arctan2(V[1, -1], V[0, -1]))
        for r in (1, 2):
            ax.add_patch(Ellipse((0, 0), 2 * r * np.sqrt(w[-1]), 2 * r * np.sqrt(w[0]), angle=ang,
                                 fill=False, color=lm.GOLD, lw=1.0, alpha=0.95))
        for i, c in zip(pick, pc):
            ax.plot(*D[i], "o", color=c, ms=4.5, mec="white", mew=0.6, zorder=6)
        if k == 0:
            arrow(ax, (0, 0), tuple(Q[:, 0] * np.sqrt(lam[0])), lm.PURPLE)
            arrow(ax, (0, 0), tuple(Q[:, 1] * np.sqrt(lam[1])), lm.PURPLE)
            ax.text(*(Q[:, 0] * np.sqrt(lam[0]) * 1.25 + [0, 0.35]), "$\\mathbf{q}_1$", color=lm.PURPLE,
                    fontsize=9, ha="center", bbox=LBL)
            ax.text(*(Q[:, 1] * np.sqrt(lam[1]) * 1.4 + [-0.55, 0]), "$\\mathbf{q}_2$", color=lm.PURPLE,
                    fontsize=9, ha="center", bbox=LBL)
        txt = {0: "$\\mathbf{C}=\\begin{pmatrix}5&2\\\\2&2\\end{pmatrix}$",
               1: "covariance $\\mathrm{diag}(6, 1)$", 2: "covariance $\\mathbf{I}$"}[k]
        if k == 0:
            txt = "covariance $\\mathbf{C}$"
        ax.text(0.5, 0.0, txt, transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim * 0.75, lim * 0.75); ax.set_aspect("equal")
        clean(ax)
        ax.set_title(ttl, fontsize=8.5, loc="left", pad=3)
        Dc = D - D.mean(0)
        print(ttl, np.round(Dc.T @ Dc / len(D), 4).tolist())
    lm.save(fig, __file__, "ch07_whitening")


# ---------------------------------------------------------------------------
def fig_centering():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((60, 2)) @ np.array([[1.1, 0.55], [-0.25, 0.5]]) + [3.2, 0.9]
    m = X.mean(0)
    # direction of max "spread" WITHOUT centring = top eigenvector of X^T X / n
    w, V = np.linalg.eigh(X.T @ X / len(X)); u_raw = V[:, -1] * np.sign(V[0, -1])
    Xc = X - m
    w, V = np.linalg.eigh(Xc.T @ Xc / len(X)); u_c = V[:, -1] * np.sign(V[0, -1])
    fig, ax = lm.figure("margin", aspect=0.95)
    ax.scatter(X[:, 0], X[:, 1], s=3, color=lm.INK, lw=0, alpha=0.75)
    ax.plot(0, 0, "o", color=lm.GRAY, ms=3)
    ax.text(0, -0.25, "origin", fontsize=7, ha="center", va="top", color=lm.GRAY)
    ax.plot([0, 6 * u_raw[0]], [0, 6 * u_raw[1]], color=lm.CORAL, lw=1.2)
    ax.plot(m[0] + np.array([-2.6, 2.6]) * u_c[0], m[1] + np.array([-2.6, 2.6]) * u_c[1],
            color=lm.ACCENT, lw=1.4)
    ax.text(4.3, 3.0, "not centred", color=lm.CORAL, fontsize=7, ha="center", va="bottom")
    ax.text(5.6, -0.5, "centred", color=lm.ACCENT, fontsize=7, ha="center", va="top")
    ax.set_xlim(-0.5, 6.5); ax.set_ylim(-1.6, 3.4); ax.set_aspect("equal")
    clean(ax)
    lm.save(fig, __file__, "ch07_centering")


if __name__ == "__main__":
    fig_camera()
    fig_shadows()
    fig_tradeoff()
    fig_plane()
    fig_regression()
    fig_whitening()
    fig_centering()
