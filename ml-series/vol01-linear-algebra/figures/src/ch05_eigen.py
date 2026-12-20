"""Chapter 5: eigenvectors as the directions a matrix does not turn.

Produces
  ch05_opening.pdf      repeated application of A lines every arrow up with v1
  ch05_fan.pdf          a fan of unit arrows and their images; turning angle
  ch05_gallery_eigen.pdf the Chapter 3 gallery with its eigen-lines drawn in
  ch05_charpoly.pdf     det(A - lambda I) for three matrices: 2, 1, 0 real roots
  ch05_diagonalise.pdf  A = V Lambda V^{-1} as three steps on a grid
  ch05_convergence.pdf  power iteration: error shrinks like |lambda2/lambda1|^k
Running example: A = [[1.5, 0.5], [1, 1]], eigenvalues 2 and 0.5 with
eigenvectors (1, 1) and (-1, 2). Everything is computed from the matrices.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

lm.setup(accent="1A5276")

FAINT = "#D5D9DE"
GRIDC = "#9DB4C8"
EIG = lm.PURPLE
LBL = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6)

A = np.array([[1.5, 0.5], [1.0, 1.0]])
V = np.array([[1.0, -1.0], [1.0, 2.0]])          # columns: eigenvectors
LAM = np.array([2.0, 0.5])
F_SHAPE = 0.75 * np.array([[0.25, 0.2], [0.55, 0.2], [0.55, 0.8], [1.05, 0.8],
                          [1.05, 1.08], [0.55, 1.08], [0.55, 1.42], [1.2, 1.42],
                          [1.2, 1.7], [0.25, 1.7]])


def arrow(ax, start, end, color, lw=1.8, ls="-", alpha=1.0, z=6, hw=0.22, hl=0.45):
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


def faint_grid(ax, n):
    for k in range(-n, n + 1):
        ax.plot([k, k], [-n, n], color=FAINT, lw=0.9 if k == 0 else 0.45, zorder=0)
        ax.plot([-n, n], [k, k], color=FAINT, lw=0.9 if k == 0 else 0.45, zorder=0)


def mapped_grid(ax, M, n=5, color=GRIDC, lw=0.5, z=1, alpha=1.0):
    t = np.linspace(-n, n, 2)
    for k in range(-n, n + 1):
        for pts in (np.column_stack([np.full(2, k), t]), np.column_stack([t, np.full(2, k)])):
            q = pts @ M.T
            ax.plot(q[:, 0], q[:, 1], color=color, lw=lw * (1.6 if k == 0 else 1), zorder=z,
                    alpha=alpha)


def eig_line(ax, v, r=6, **kw):
    v = np.asarray(v, float) / np.linalg.norm(v)
    style = dict(color=EIG, lw=1.0, ls=(0, (4, 2)), zorder=2)
    style.update(kw)
    ax.plot([-r * v[0], r * v[0]], [-r * v[1], r * v[1]], **style)


# ---------------------------------------------------------------------------
def fig_opening():
    ks = [0, 1, 2, 3, 5]
    fig, axes = plt.subplots(1, len(ks), figsize=(lm.WIDTHS["wide"], 1.75))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.84, wspace=0.04)
    angles = np.deg2rad(np.arange(0, 360, 22.5) + 8)
    X = np.column_stack([np.cos(angles), np.sin(angles)])
    # which side of the v2-line each arrow starts on decides its final end
    c = np.linalg.solve(V, X.T)            # coefficients on v1, v2
    side = np.sign(c[0])
    circ = np.linspace(0, 2 * np.pi, 200)
    C = np.column_stack([np.cos(circ), np.sin(circ)])
    lim = 1.55
    for ax, k in zip(axes, ks):
        Mk = np.linalg.matrix_power(A, k) / LAM[0] ** k
        eig_line(ax, V[:, 0], r=lim * 1.1, lw=0.9)
        if k == 0:   # the v2-line splits the arrows into those ending blue / orange
            eig_line(ax, V[:, 1], r=lim * 1.1, lw=0.9, color=lm.GRAY, ls=(0, (1.2, 1.2)))
        E = C @ Mk.T
        ax.fill(E[:, 0], E[:, 1], color=lm.GOLD, alpha=0.16, lw=0, zorder=1)
        ax.plot(E[:, 0], E[:, 1], color=lm.GOLD, lw=0.8, alpha=0.8, zorder=1)
        Y = X @ Mk.T
        for y, s in zip(Y, side):
            arrow(ax, (0, 0), y, lm.BLUE if s > 0 else lm.CORAL, lw=1.1, hw=0.14, hl=0.3)
        frame(ax, lim)
        title = "start" if k == 0 else (f"after {k} round" + ("s" if k > 1 else ""))
        ax.set_title(title, fontsize=8.5, pad=2)
    axes[0].text(1.05, 1.27, r"line of $\mathbf{v}_1$", color=EIG, fontsize=7.5, ha="center")
    axes[0].text(0.62, -1.5, r"line of $\mathbf{v}_2$", color=lm.GRAY, fontsize=7.5, ha="right",
                 va="center")
    lm.save(fig, __file__, "ch05_opening")


# ---------------------------------------------------------------------------
def signed_angle(x, y):
    return np.degrees(np.arctan2(x[0] * y[1] - x[1] * y[0], x @ y))


def fig_fan():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    ax = fig.add_axes([0.0, 0.0, 0.44, 0.93])
    ax2 = fig.add_axes([0.56, 0.17, 0.43, 0.70])

    # (a) the fan
    phis = np.deg2rad(np.arange(0, 180, 18) + 9)
    e1 = np.arctan2(V[1, 0], V[0, 0]); e2 = np.arctan2(V[1, 1], V[0, 1])
    circ = np.linspace(0, 2 * np.pi, 200)
    C = np.column_stack([np.cos(circ), np.sin(circ)])
    ax.plot(C[:, 0], C[:, 1], color="#C9CDD3", lw=0.8, zorder=0)
    E = C @ A.T
    ax.plot(E[:, 0], E[:, 1], color=lm.GOLD, lw=0.9, zorder=0)
    faint_axes(ax, 2.5)
    for v in V.T:
        eig_line(ax, v, r=2.75, lw=0.9)
    for p in phis:
        x = np.array([np.cos(p), np.sin(p)])
        y = A @ x
        arrow(ax, (0, 0), x, "#B9BEC5", lw=0.9, hw=0.13, hl=0.28, z=3)
        arrow(ax, (0, 0), y, lm.ACCENT, lw=1.0, hw=0.14, hl=0.3, z=4, alpha=0.8)
        ax.plot([x[0], y[0]], [x[1], y[1]], color=lm.ACCENT, lw=0.5, ls=":", alpha=0.7, zorder=2)
    for p, lamb in ((e1, 2.0), (e2, 0.5)):
        x = np.array([np.cos(p), np.sin(p)])
        y = A @ x
        arrow(ax, (0, 0), x, EIG, lw=1.0, z=7, hw=0.15, hl=0.3, alpha=0.5)
        arrow(ax, (0, 0), y, EIG, lw=2.1, z=8, hw=0.2, hl=0.4)
    ax.text(1.5, 1.5, r"$\mathbf{A}\mathbf{v}_1 = 2\,\mathbf{v}_1$", color=EIG,
            fontsize=8.5, ha="left", va="bottom", bbox=LBL, zorder=9)
    tip = 0.5 * np.array([np.cos(e2), np.sin(e2)])
    ax.annotate(r"$\mathbf{A}\mathbf{v}_2 = 0.5\,\mathbf{v}_2$", xy=tip, xytext=(-2.55, 1.95),
                color=EIG, fontsize=8.5, ha="left", va="center", zorder=9,
                arrowprops=dict(arrowstyle="-|>", color=EIG, lw=0.8, shrinkA=2, shrinkB=2,
                                connectionstyle="arc3,rad=-0.2"))
    ax.text(-2.55, -1.95, "grey: unit arrows $\\mathbf{x}$\nblue: their images $\\mathbf{A}\\mathbf{x}$"
            "\npurple: eigen-directions", fontsize=7.5, color=lm.INK, va="top", linespacing=1.35)
    frame(ax, (-2.6, 2.75, -2.6, 2.45))
    ax.set_title("(a) unit arrows and where $\\mathbf{A}$ sends them", fontsize=8.5, loc="left",
                 pad=2)

    # (b) turning angle vs direction
    ph = np.linspace(0, 180, 721)
    ang = []
    for p in ph:
        x = np.array([np.cos(np.deg2rad(p)), np.sin(np.deg2rad(p))])
        ang.append(signed_angle(x, A @ x))
    ang = np.array(ang)
    ax2.axhline(0, color=lm.GRAY, lw=0.6)
    ax2.fill_between(ph, ang, 0, where=ang > 0, color=lm.BLUE, alpha=0.10, lw=0)
    ax2.fill_between(ph, ang, 0, where=ang < 0, color=lm.CORAL, alpha=0.10, lw=0)
    ax2.plot(ph, ang, color=lm.ACCENT, lw=1.6)
    for e in (np.degrees(e1), np.degrees(e2)):
        ax2.plot([e], [0], "o", color=EIG, ms=5.5, mec="white", mew=0.8, zorder=5)
    ax2.text(np.degrees(e1), -6, r"$\mathbf{v}_1$" + "\n45°", color=EIG, fontsize=8,
             ha="right", va="top")
    ax2.text(np.degrees(e2) + 4, -6, r"$\mathbf{v}_2$" + "\n116.6°", color=EIG, fontsize=8,
             ha="left", va="top")
    ax2.text(148, 12, "turned\nanticlockwise", fontsize=7.5, ha="center", color=lm.BLUE)
    ax2.text(80, -14, "turned\nclockwise", fontsize=7.5, ha="center", color=lm.CORAL)
    ax2.set_xlim(0, 180); ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xticklabels([f"{t}°" for t in [0, 45, 90, 135, 180]])
    ax2.set_ylim(-35, 55); ax2.set_yticks([-30, 0, 30])
    ax2.set_yticklabels([f"{t}°" for t in [-30, 0, 30]])
    ax2.set_xlabel(r"direction of the unit arrow $\mathbf{x}$")
    ax2.set_ylabel(r"angle from $\mathbf{x}$ to $\mathbf{A}\mathbf{x}$")
    ax2.set_title("(b) how far each direction is turned", fontsize=8.5, loc="left", pad=6)
    lm.save(fig, __file__, "ch05_fan")


# ---------------------------------------------------------------------------
def fig_gallery_eigen():
    th = np.deg2rad(30)
    u = np.array([np.cos(th), np.sin(th)])
    up = np.array([-np.sin(th), np.cos(th)])
    s2 = 1 / np.sqrt(2)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    panels = [
        ("(a) scale", np.array([[1.5, 0], [0, 0.6]]),
         [((1, 0), "1.5"), ((0, 1), "0.6")]),
        ("(b) rotate by 30°", R, []),
        ("(c) shear", np.array([[1, 0.8], [0, 1]]), [((1, 0), "1")]),
        ("(d) reflect in the line $x_2 = x_1$", np.array([[0, 1], [1, 0]]),
         [((s2, s2), "1"), ((s2, -s2), "−1")]),
        ("(e) project onto a line", np.outer(u, u), [(tuple(u), "1"), (tuple(up), "0")]),
        ("(f) stretch one diagonal, squash the other", np.array([[1.25, 0.75], [0.75, 1.25]]),
         [((s2, s2), "2"), ((s2, -s2), "0.5")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 4.55))
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.95, wspace=0.08, hspace=0.16)
    lim = 2.05
    for ax, (title, M, eigs) in zip(axes.flat, panels):
        faint_grid(ax, 3)
        mapped_grid(ax, M, n=5, color=GRIDC, lw=0.45, alpha=0.7)
        for v, lab in eigs:
            v = np.array(v, float)
            eig_line(ax, v, r=3, lw=1.3, ls="-", alpha=0.35)
            # a before/after pair on the eigen-line
            p = 1.2 * v
            Mp = M @ p
            arrow(ax, (0, 0), p, "white", lw=3.2, z=5, hw=0.2, hl=0.4)
            arrow(ax, (0, 0), p, EIG, lw=1.0, z=6, hw=0.2, hl=0.4, alpha=0.45)
            if np.linalg.norm(Mp) > 1e-6:
                arrow(ax, (0, 0), Mp, EIG, lw=2.0, z=7, hw=0.22, hl=0.45)
            else:
                ax.plot([0], [0], "o", color=EIG, ms=4.5, zorder=8)
            # label lambda beside the line, offset perpendicular to it
            perp = np.array([-v[1], v[0]])
            q = 1.55 * v + 0.28 * perp
            if lab == "−1":
                q = -1.55 * v - 0.28 * perp
            ax.text(q[0], q[1], r"$\lambda=$" + lab, color=EIG, fontsize=8, ha="center",
                    va="center", bbox=LBL, zorder=9)
        # a generic arrow, which does turn
        g = {"(c)": np.array([-0.6, 1.1]), "(f)": np.array([-0.35, 1.2])}.get(title[:3],
                                                                             np.array([0.35, 1.25]))
        if title.startswith("(b)"):
            for gg in (np.array([1.3, 0.0]), np.array([0.0, 1.3]), np.array([-0.92, 0.92]),
                       np.array([0.92, -0.92])):
                arrow(ax, (0, 0), gg, "#B9BEC5", lw=1.0, hw=0.16, hl=0.32, z=4)
                arrow(ax, (0, 0), R @ gg, lm.ACCENT, lw=1.4, hw=0.18, hl=0.36, z=5)
            ax.text(0, -1.75, "no direction survives", fontsize=8, ha="center", color=lm.INK,
                    bbox=LBL, zorder=9)
        else:
            arrow(ax, (0, 0), g, "#B9BEC5", lw=1.0, hw=0.16, hl=0.32, z=4)
            arrow(ax, (0, 0), M @ g, lm.ACCENT, lw=1.4, hw=0.18, hl=0.36, z=5)
        frame(ax, lim)
        ax.set_title(title, fontsize=8.5, loc="left", pad=2)
    lm.save(fig, __file__, "ch05_gallery_eigen")


# ---------------------------------------------------------------------------
def fig_charpoly():
    th = np.deg2rad(30)
    cases = [
        ("(a) our matrix $\\mathbf{A}$", A, [0.5, 2.0], "two real roots"),
        ("(b) the shear", np.array([[1, 0.8], [0, 1]]), [1.0], "one repeated root"),
        ("(c) rotation by 30°", np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]),
         [], "no real roots"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95), sharey=True)
    plt.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.86, wspace=0.12)
    lam = np.linspace(-0.4, 2.6, 300)
    for ax, (title, M, roots, note) in zip(axes, cases):
        tr, det = np.trace(M), np.linalg.det(M)
        p = lam ** 2 - tr * lam + det
        ax.axhline(0, color=lm.GRAY, lw=0.6)
        ax.plot(lam, p, color=lm.ACCENT, lw=1.7)
        for r in roots:
            ax.plot([r], [0], "o", color=EIG, ms=5.5, mec="white", mew=0.8, zorder=5)
            ax.text(r, -0.32, f"{r:g}", color=EIG, fontsize=8, ha="center", va="top")
        ax.set_xlim(-0.4, 2.6); ax.set_ylim(-0.8, 2.2)
        ax.set_xticks([0, 1, 2])
        ax.set_title(title, fontsize=8.5, loc="left", pad=3)
        ax.text(1.1, 1.85, note, fontsize=8, ha="center", color=lm.INK)
        ax.set_xlabel(r"$\lambda$", labelpad=1)
    axes[0].set_ylabel(r"$\det(\mathbf{M}-\lambda\mathbf{I})$")
    lm.save(fig, __file__, "ch05_charpoly")


# ---------------------------------------------------------------------------
def eigen_grid(ax, P, n=4, color=GRIDC, lw=0.55, z=1):
    """Lines parallel to the columns of P through integer combinations."""
    t = np.linspace(-n, n, 2)
    for k in range(-n, n + 1):
        for pts in (np.column_stack([np.full(2, k), t]), np.column_stack([t, np.full(2, k)])):
            q = pts @ P.T
            ax.plot(q[:, 0], q[:, 1], color=color, lw=lw * (1.7 if k == 0 else 1), zorder=z)


def fig_diagonalise():
    Vn = V.copy()                       # columns v1 = (1, 1), v2 = (-1, 2)
    Vinv = np.linalg.inv(Vn)
    L = np.diag(LAM)
    shape = Vn @ (0.75 * F_SHAPE + np.array([0.3, -0.25])).T   # an F drawn in eigen-coordinates
    shape = shape.T
    stages = [  # (title, matrix applied to the original plane, which grid)
        ("(a) start: the eigen-grid", np.eye(2)),
        ("(b) after $\\mathbf{V}^{-1}$: eigen-coordinates", Vinv),
        ("(c) after $\\mathbf{\\Lambda}$: scale each axis", L @ Vinv),
        ("(d) after $\\mathbf{V}$: back again", Vn @ L @ Vinv),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.0))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.80, wspace=0.18)
    lim = (-2.2, 2.6, -1.7, 2.6)
    for i, (ax, (title, T)) in enumerate(zip(axes, stages)):
        faint_axes(ax, 2.2)
        eigen_grid(ax, T @ Vn, n=5, lw=0.5)
        ax.add_patch(Polygon(shape @ T.T, closed=True, fc=lm.GOLD, ec="#A97A10",
                             alpha=0.9, lw=0.7, zorder=4))
        a, b = T @ Vn[:, 0], T @ Vn[:, 1]
        arrow(ax, (0, 0), a, lm.CORAL, lw=1.7, hw=0.18, hl=0.36, z=6)
        arrow(ax, (0, 0), b, lm.GREEN, lw=1.7, hw=0.18, hl=0.36, z=6)
        frame(ax, lim)
        ax.set_title(title, fontsize=7.6, loc="left", pad=2)
    # labels for the arrows
    axes[0].text(1.15, 0.75, r"$\mathbf{v}_1$", color=lm.CORAL, fontsize=8.5, ha="left")
    axes[0].text(-1.1, 1.75, r"$\mathbf{v}_2$", color=lm.GREEN, fontsize=8.5, ha="right")
    axes[1].text(0.3, -0.6, r"$\mathbf{e}_1$", color=lm.CORAL, fontsize=8.5, ha="center")
    axes[1].text(-0.4, 0.55, r"$\mathbf{e}_2$", color=lm.GREEN, fontsize=8.5, ha="center")
    axes[2].text(1.0, -0.4, r"$2\mathbf{e}_1$", color=lm.CORAL, fontsize=8.5, ha="center")
    axes[2].text(-0.15, 0.62, r"$0.5\mathbf{e}_2$", color=lm.GREEN, fontsize=8, ha="right")
    axes[3].text(2.1, 1.55, r"$2\mathbf{v}_1$", color=lm.CORAL, fontsize=8.5, ha="left")
    axes[3].text(-0.6, 1.05, r"$0.5\mathbf{v}_2$", color=lm.GREEN, fontsize=8, ha="right")
    lm.save(fig, __file__, "ch05_diagonalise")


# ---------------------------------------------------------------------------
def fig_convergence():
    fig, ax = lm.figure("text", aspect=0.5)
    x0 = np.array([1.0, 0.0])
    v1 = V[:, 0] / np.linalg.norm(V[:, 0])
    Vinv = np.linalg.inv(V)
    ks = np.arange(0, 26)
    cases = [(0.5, lm.ACCENT, r"$\lambda_2/\lambda_1 = 0.25$ (our $\mathbf{A}$)"),
             (1.0, lm.GREEN, r"$\lambda_2/\lambda_1 = 0.5$"),
             (1.8, lm.CORAL, r"$\lambda_2/\lambda_1 = 0.9$")]
    for l2, col, lab in cases:
        M = V @ np.diag([2.0, l2]) @ Vinv
        errs = []
        x = x0.copy()
        for k in ks:
            if k > 0:
                x = M @ x
                x = x / np.linalg.norm(x)
            cross = abs(x[0] * v1[1] - x[1] * v1[0])       # stable angle via atan2
            errs.append(np.degrees(np.arctan2(cross, abs(x @ v1))))
        errs = np.array(errs)
        ok = errs > 1e-12
        ax.semilogy(ks[ok], errs[ok], "o-", color=col, ms=2.8, lw=1.3)
        pos = {0.5: (6.0, 1e-10, "left"), 1.0: (14.5, 3e-3, "left"), 1.8: (17, 0.9, "left")}[l2]
        ax.text(pos[0], pos[1], lab, color=col, fontsize=8, va="center", ha=pos[2])
    ax.set_xlabel(r"round $k$ (number of times the matrix has been applied)")
    ax.set_ylabel(r"angle to $\mathbf{v}_1$ (degrees)")
    ax.set_xlim(0, 25)
    ax.set_ylim(1e-12, 300)
    ax.set_yticks([1e2, 1e-1, 1e-4, 1e-7, 1e-10])
    lm.save(fig, __file__, "ch05_convergence")


if __name__ == "__main__":
    fig_opening()
    fig_fan()
    fig_gallery_eigen()
    fig_charpoly()
    fig_diagonalise()
    fig_convergence()
