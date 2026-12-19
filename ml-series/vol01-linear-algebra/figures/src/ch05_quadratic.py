"""Chapter 5: symmetric matrices, quadratic forms and ellipses.

Produces
  ch05_symmetric.pdf   circle -> ellipse under a non-symmetric A and a symmetric
                       S with the same eigenvalues (2 and 0.5)
  ch05_quadratic.pdf   surfaces z = x^T M x: bowl (positive definite), saddle
                       (indefinite), trough (positive semidefinite)
  ch05_ellipse.pdf     level sets of x^T S x for S = [[5, 2], [2, 2]] with the
                       eigen-axes and semi-axis lengths sqrt(c / lambda)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="1A5276")

FAINT = "#D5D9DE"
EIG = lm.PURPLE
LBL = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6)


def arrow(ax, start, end, color, lw=1.8, ls="-", alpha=1.0, z=6, hw=0.2, hl=0.4):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, ls=ls, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def frame(ax, lim):
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.set_axis_off()


def line(ax, v, r, **kw):
    v = np.asarray(v, float) / np.linalg.norm(v)
    ax.plot([-r * v[0], r * v[0]], [-r * v[1], r * v[1]], **kw)


# ---------------------------------------------------------------------------
def fig_symmetric():
    A = np.array([[1.5, 0.5], [1.0, 1.0]])
    S = np.array([[1.25, 0.75], [0.75, 1.25]])
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.9))
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.9, wspace=0.05)
    t = np.linspace(0, 2 * np.pi, 300)
    C = np.column_stack([np.cos(t), np.sin(t)])
    lim = (-2.0, 2.0, -1.75, 1.75)
    titles = ["(a) non-symmetric $\\mathbf{A}$: eigenvalues 2 and 0.5",
              "(b) symmetric $\\mathbf{S}$: eigenvalues 2 and 0.5"]
    for ax, M, title in zip(axes, (A, S), titles):
        ax.plot([-1.9, 1.9], [0, 0], color=FAINT, lw=0.8, zorder=0)
        ax.plot([0, 0], [-1.7, 1.7], color=FAINT, lw=0.8, zorder=0)
        ax.plot(C[:, 0], C[:, 1], color="#C9CDD3", lw=0.9, zorder=1)
        E = C @ M.T
        ax.fill(E[:, 0], E[:, 1], color=lm.GOLD, alpha=0.13, lw=0, zorder=1)
        ax.plot(E[:, 0], E[:, 1], color=lm.GOLD, lw=1.1, zorder=2)
        # the ellipse's own axes (longest and shortest radius)
        r = np.linalg.norm(E, axis=1)
        imax, imin = np.argmax(r), np.argmin(r)
        for i in (imax, imin):
            ax.plot([-E[i, 0], E[i, 0]], [-E[i, 1], E[i, 1]], color=lm.GRAY, lw=0.9,
                    ls=(0, (1.5, 1.5)), zorder=3)
        # eigen-directions
        w, U = np.linalg.eig(M)
        w = np.real(w); U = np.real(U)
        for k in range(2):
            u = U[:, k] / np.linalg.norm(U[:, k])
            if u[1] < 0 or (abs(u[1]) < 1e-12 and u[0] < 0):
                u = -u
            line(ax, u, 1.9, color=EIG, lw=0.9, ls=(0, (4, 2)), zorder=3)
            arrow(ax, (0, 0), u, EIG, lw=1.0, alpha=0.5, z=5, hw=0.16, hl=0.32)
            arrow(ax, (0, 0), w[k] * u, EIG, lw=2.0, z=6)
        if M is A:
            e = E[imin] if E[imin, 0] > 0 else -E[imin]
            ax.annotate("ellipse's\nshort axis", xy=1.0 * e, xytext=(1.15, -1.2), fontsize=7.5,
                        color=lm.GRAY, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.7, shrinkA=1,
                                        shrinkB=2))
        frame(ax, lim)
        ax.set_title(title, fontsize=8.5, loc="left", pad=2)
    axes[0].text(1.45, 1.05, "$\\mathbf{v}_1$", color=EIG, fontsize=9, ha="left")
    axes[0].text(-0.28, 1.0, "$\\mathbf{v}_2$", color=EIG, fontsize=9, ha="left")
    axes[1].text(1.45, 1.05, "$\\mathbf{q}_1$", color=EIG, fontsize=9, ha="left")
    axes[1].text(-0.5, 0.88, "$\\mathbf{q}_2$", color=EIG, fontsize=9, ha="left")
    lm.save(fig, __file__, "ch05_symmetric")


# ---------------------------------------------------------------------------
def fig_quadratic():
    cases = [
        ("(a) positive definite: a bowl", np.array([[5.0, 2.0], [2.0, 2.0]]), 0.4,
         "eigenvalues 6 and 1"),
        ("(b) indefinite: a saddle", np.array([[1.0, 2.0], [2.0, -2.0]]), 0.5,
         "eigenvalues 2 and $-3$"),
        ("(c) semidefinite: a trough", np.array([[1.0, 1.0], [1.0, 1.0]]), 1.2,
         "eigenvalues 2 and 0"),
    ]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
    cm = LinearSegmentedColormap.from_list("q", ["#F4F7FA", "#9DB4C8", lm.ACCENT])
    cm_div = LinearSegmentedColormap.from_list("qd", [lm.CORAL, "#F4F4F4", lm.ACCENT])
    r = np.linspace(0, 1, 30)
    th = np.linspace(0, 2 * np.pi, 73)
    R, TH = np.meshgrid(r, th)
    X, Y = R * np.cos(TH), R * np.sin(TH)
    zmin = -2.4
    for i, (title, M, sc, note) in enumerate(cases):
        ax = fig.add_axes([0.005 + i * 0.333, 0.08, 0.33, 0.86], projection="3d")
        Z = sc * (M[0, 0] * X ** 2 + 2 * M[0, 1] * X * Y + M[1, 1] * Y ** 2)
        norm = plt.Normalize(-2.2, 2.2) if i == 1 else plt.Normalize(-0.4, 2.6)
        ax.plot_surface(X, Y, Z, cmap=cm_div if i == 1 else cm, norm=norm, rstride=1, cstride=1,
                        linewidth=0.12, edgecolor=(1, 1, 1, 0.3), antialiased=True, alpha=0.96)
        levels = {0: [0.04, 0.1, 0.18, 0.28, 0.4, 0.6, 0.9, 1.3],
                  1: np.linspace(-1.5, 1.0, 11), 2: np.linspace(0.15, 2.4, 7)}[i]
        g = np.linspace(-1.3, 1.3, 200)
        GX, GY = np.meshgrid(g, g)
        GZ = sc * (M[0, 0] * GX ** 2 + 2 * M[0, 1] * GX * GY + M[1, 1] * GY ** 2)
        GZ = np.where(GX ** 2 + GY ** 2 <= 1.0, GZ, np.nan)
        ax.contour(GX, GY, GZ, levels=levels, zdir="z", offset=zmin, colors=[lm.ACCENT],
                   linewidths=0.6, alpha=0.85)
        tt = np.linspace(0, 2 * np.pi, 100)
        ax.plot(np.cos(tt), np.sin(tt), np.full_like(tt, zmin), color=FAINT, lw=0.6)
        w, U = np.linalg.eigh(M)
        for k in range(2):
            u = U[:, k]
            ax.plot([-u[0], u[0]], [-u[1], u[1]], [zmin, zmin], color=EIG, lw=1.0,
                    ls=(0, (4, 2)))
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(zmin, 2.4)
        ax.view_init(elev=22, azim=[-58, -22, -40][i])
        rim = sc * (M[0, 0] * np.cos(tt) ** 2 + 2 * M[0, 1] * np.cos(tt) * np.sin(tt)
                    + M[1, 1] * np.sin(tt) ** 2)
        ax.plot(np.cos(tt), np.sin(tt), rim, color=lm.ACCENT, lw=0.7, alpha=0.8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_visible(False)
            a.line.set_color((0, 0, 0, 0))
        ax.grid(False)
        ax.set_box_aspect((1, 1, 1.0), zoom=1.25)
        fig.text(0.005 + i * 0.333 + 0.01, 0.95, title, fontsize=8.5, ha="left", va="bottom")
        fig.text(0.005 + i * 0.333 + 0.165, 0.02, note, ha="center", fontsize=8, color=lm.INK)
    lm.save(fig, __file__, "ch05_quadratic")


# ---------------------------------------------------------------------------
def fig_ellipse():
    S = np.array([[5.0, 2.0], [2.0, 2.0]])
    q1 = np.array([2.0, 1.0]) / np.sqrt(5)   # lambda = 6
    q2 = np.array([-1.0, 2.0]) / np.sqrt(5)  # lambda = 1
    fig, ax = lm.figure("text", aspect=0.78)
    g = np.linspace(-3.2, 3.2, 400)
    X, Y = np.meshgrid(g, g)
    Z = S[0, 0] * X ** 2 + 2 * S[0, 1] * X * Y + S[1, 1] * Y ** 2
    ax.contourf(X, Y, Z, levels=[0, 1, 2, 3, 4, 5, 6], cmap=LinearSegmentedColormap.from_list(
        "e", ["#E3ECF3", "#FBFCFD"]), alpha=1.0, zorder=0)
    cs = ax.contour(X, Y, Z, levels=[1, 2, 3, 4, 5], colors=["#9DB4C8"], linewidths=0.6, zorder=1)
    ax.contour(X, Y, Z, levels=[6], colors=[lm.ACCENT], linewidths=1.6, zorder=2)
    ax.plot([-3.3, 3.3], [0, 0], color=FAINT, lw=0.8, zorder=0)
    ax.plot([0, 0], [-2.9, 2.9], color=FAINT, lw=0.8, zorder=0)
    ax.text(3.25, 0.08, "$x_1$", fontsize=8.5, color=lm.GRAY, ha="right", va="bottom")
    ax.text(0.08, 2.85, "$x_2$", fontsize=8.5, color=lm.GRAY, ha="left", va="top")
    for q, lam, col in ((q1, 6, lm.CORAL), (q2, 1, lm.GREEN)):
        line(ax, q, 3.0, color=EIG, lw=0.8, ls=(0, (4, 2)), zorder=2)
        arrow(ax, (0, 0), np.sqrt(6 / lam) * q, col, lw=2.0, z=5, hw=0.18, hl=0.36)
    p1 = 1.0 * q1
    p2 = np.sqrt(6) * q2
    ax.text(1.05, 0.62, "semi-axis $\\sqrt{6/6}=1$\nalong $\\mathbf{q}_1$ ($\\lambda_1=6$)",
            color=lm.CORAL, fontsize=8, ha="left", va="bottom", bbox=LBL, zorder=6)
    ax.text(p2[0] - 0.15, p2[1] + 0.05, "semi-axis $\\sqrt{6/1}\\approx 2.45$\nalong $\\mathbf{q}_2$ ($\\lambda_2=1$)",
            color=lm.GREEN, fontsize=8, ha="right", va="center", bbox=LBL, zorder=6)
    ax.text(2.0, -2.2, "$\\mathbf{x}^{\\mathsf{T}}\\mathbf{S}\\mathbf{x} = 6$", color=lm.ACCENT,
            fontsize=9, ha="left", bbox=LBL, zorder=6)
    ax.text(-3.25, -2.75, "thin contours: $\\mathbf{x}^{\\mathsf{T}}\\mathbf{S}\\mathbf{x} = 1,2,3,4,5$",
            fontsize=7.5, color=lm.GRAY, ha="left")
    ax.set_xlim(-3.3, 3.3); ax.set_ylim(-2.9, 2.9)
    ax.set_aspect("equal"); ax.set_axis_off()
    lm.save(fig, __file__, "ch05_ellipse")


if __name__ == "__main__":
    fig_symmetric()
    fig_quadratic()
    fig_ellipse()
