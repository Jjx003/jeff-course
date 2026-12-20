"""Chapter 4: the Hessian -- directional curvature, the quadratic zoo, critical points,
the line-fitting loss, and degenerate flat spots."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from ch04_common import lm, TERRAIN, clean3d, bare3d, arrow, frame

DIV = LinearSegmentedColormap.from_list("curv", [lm.BLUE, "#D9D9D9", lm.CORAL])


def fig_directional():
    H = np.array([[1.0, 2.0], [2.0, -2.0]])
    lam, V = np.linalg.eigh(H)           # -3, 2
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=2)
    angles = np.radians(np.arange(0, 180, 15))
    # (a) contour map with direction lines
    ax = fig.add_axes([0.0, 0.13, 0.30, 0.74])
    s = np.linspace(-1.5, 1.5, 241); X, Y = np.meshgrid(s, s)
    Z = 0.5*(H[0, 0]*X**2 + 2*H[0, 1]*X*Y + H[1, 1]*Y**2)
    ax.contourf(X, Y, Z, levels=np.linspace(-3.5, 3.5, 15), cmap=TERRAIN, alpha=0.55)
    ax.contour(X, Y, Z, levels=np.linspace(-3.5, 3.5, 15), colors=lm.ACCENT, linewidths=0.4, negative_linestyles='solid')
    for a in angles:
        u = np.array([np.cos(a), np.sin(a)]); c = u @ H @ u
        ax.plot([-1.35*u[0], 1.35*u[0]], [-1.35*u[1], 1.35*u[1]], color=DIV(norm(c)), lw=1.3)
    for k, (l, txt) in enumerate(zip(lam, [r"$\lambda=-3$", r"$\lambda=2$"])):
        v = V[:, k] * (1 if V[0, k] > 0 else -1)
        arrow(ax, (0, 0), tuple(1.1*v), lm.INK, lw=1.3, z=8)
        ax.text(*(1.22*v + np.array([0.0, 0.12 if l > 0 else -0.1])), txt, fontsize=8, ha="center",
                va="center", color=lm.INK, zorder=9,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    ax.set_xticks([]); ax.set_yticks([]); frame(ax)
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=1)
    fig.text(0.0, 0.97, "(a) directions through a saddle", fontsize=8.5, va="top")
    # (b) the slices
    ax = fig.add_axes([0.375, 0.17, 0.25, 0.70])
    t = np.linspace(-1.2, 1.2, 200)
    for a in angles:
        u = np.array([np.cos(a), np.sin(a)]); c = u @ H @ u
        ax.plot(t, 0.5*c*t**2, color=DIV(norm(c)), lw=1.2)
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-2.3, 1.6)
    ax.set_xlabel("distance $t$ along the direction", labelpad=1)
    ax.set_ylabel(r"$f(t\,\mathbf{u})$", labelpad=1)
    ax.text(0, 1.45, "bends up", color=lm.CORAL, fontsize=7.5, ha="center")
    ax.text(0, -2.2, "bends down", color=lm.BLUE, fontsize=7.5, ha="center")
    fig.text(0.34, 0.97, "(b) the slice in each direction", fontsize=8.5, va="top")
    # (c) curvature as a function of angle
    ax = fig.add_axes([0.72, 0.17, 0.27, 0.70])
    th = np.linspace(0, np.pi, 400)
    U = np.stack([np.cos(th), np.sin(th)])
    curv = np.einsum("in,ij,jn->n", U, H, U)
    pts = np.array([np.degrees(th), curv]).T.reshape(-1, 1, 2)
    from matplotlib.collections import LineCollection
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=DIV, norm=norm, lw=2.2); lc.set_array(curv[:-1])
    ax.add_collection(lc)
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    for l in lam:
        ax.axhline(l, color=lm.GRAY, lw=0.6, ls=(0, (3, 3)), zorder=0)
    tmax = np.degrees(np.arctan2(1, 2)); tmin = tmax + 90
    ax.plot([tmax], [2], "o", ms=3.5, color=lm.INK); ax.plot([tmin], [-3], "o", ms=3.5, color=lm.INK)
    ax.text(tmax + 6, 2.05, r"max $=\lambda_{\max}=2$", fontsize=7.5, va="bottom")
    ax.text(tmin - 4, -3.05, r"min $=\lambda_{\min}=-3$", fontsize=7.5, va="top", ha="center")
    ax.plot([0, 90], [1, -2], "s", ms=3.2, color=lm.GOLD, mec=lm.WARN, mew=0.6)
    lm.annotate(ax, "$H_{11}=1$\n($x$-axis)", xy=(1.5, 1.0), xytext=(18, -1.9), color=lm.WARN)
    lm.annotate(ax, "$H_{22}=-2$\n($y$-axis)", xy=(90, -2.0), xytext=(128, 0.6), color=lm.WARN)
    ax.set_xlim(0, 180); ax.set_ylim(-3.9, 2.9)
    ax.set_xticks([0, 45, 90, 135, 180]); ax.set_xticklabels(["0°", "45°", "90°", "135°", "180°"])
    ax.set_xlabel(r"direction angle $\theta$", labelpad=1)
    ax.set_ylabel(r"curvature $\mathbf{u}^{\mathsf{T}}\mathbf{H}\mathbf{u}$", labelpad=0)
    fig.text(0.69, 0.97, "(c) curvature against direction", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch04_directional_curvature")


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def fig_zoo():
    cases = [("(a) minimum", (3.0, 1.0), "both $\\lambda>0$"),
             ("(b) maximum", (-3.0, -1.0), "both $\\lambda<0$"),
             ("(c) saddle", (3.0, -1.0), "mixed signs"),
             ("(d) flat trough", (3.0, 0.0), "one $\\lambda=0$")]
    Q = rot(30)
    AZ = [-60, -60, -15, -95]   # per-panel viewpoints that show each shape best
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.3))
    w = 0.25
    s = np.linspace(-1.6, 1.6, 121); X, Y = np.meshgrid(s, s)
    for i, (title, lams, tag) in enumerate(cases):
        H = Q @ np.diag(lams) @ Q.T
        Z = 0.5*(H[0, 0]*X**2 + 2*H[0, 1]*X*Y + H[1, 1]*Y**2)
        ax = fig.add_axes([i*w - 0.01, 0.50, w + 0.02, 0.45], projection="3d")
        # Domain chosen so the rim is as tidy as possible: an ellipse that is a
        # level set for the bowl and dome, a disc for the saddle, and a strip
        # aligned with the eigenvectors for the flat trough.
        rr, tt = np.meshgrid(np.linspace(0, 1, 30), np.linspace(0, 2*np.pi, 97))
        if lams[1] == 0:
            a, b = np.meshgrid(np.linspace(-0.75, 0.75, 31), np.linspace(-1.6, 1.6, 61))
            Z1, Z2 = a, b
        elif lams[0]*lams[1] > 0:
            R = 1.7
            Z1 = R*rr*np.cos(tt)/np.sqrt(abs(lams[0])); Z2 = R*rr*np.sin(tt)/np.sqrt(abs(lams[1]))
        else:
            Z1, Z2 = 1.25*rr*np.cos(tt), 1.25*rr*np.sin(tt)
        PX = Q[0, 0]*Z1 + Q[0, 1]*Z2; PY = Q[1, 0]*Z1 + Q[1, 1]*Z2
        PZ = 0.5*(lams[0]*Z1**2 + lams[1]*Z2**2)
        lo = min(PZ.min(), -0.2); hi = max(PZ.max(), 0.2)
        ax.plot_surface(PX, PY, PZ, cmap=TERRAIN, rstride=1, cstride=1, lw=0.1,
                        edgecolor=(1, 1, 1, 0.25), vmin=lo - 0.35*(hi - lo), vmax=hi)
        ax.scatter([0], [0], [0], s=9, color=lm.CORAL, depthshade=False, zorder=10)
        bare3d(ax); ax.computed_zorder = False
        ax.view_init(elev=28, azim=AZ[i]); ax.set_box_aspect((1, 1, 0.7), zoom=1.25)
        fig.text(i*w + 0.02, 0.99, title, fontsize=8.5, va="top")
        ax2 = fig.add_axes([i*w + 0.03, 0.07, w - 0.06, 0.40])
        if lams[1] == 0:
            levels = np.linspace(0.05, 3.5, 8)
        else:
            m = np.abs(Z).max(); levels = np.linspace(Z.min(), Z.max(), 14)
        ax2.contourf(X, Y, Z, levels=40, cmap=TERRAIN, alpha=0.38)
        ax2.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=0.45, negative_linestyles='solid')
        for k, l in enumerate(lams):
            v = Q[:, k]
            ln = 1.0
            col = lm.CORAL if l > 0 else (lm.BLUE if l < 0 else lm.GRAY)
            arrow(ax2, (0, 0), tuple(ln*v), col, lw=1.3, z=8, hw=0.22, hl=0.4)
            off = np.array([0.0, 0.0])
            ax2.text(*(ln*v*1.32 + off), f"{l:g}", color=col, fontsize=8, ha="center", va="center",
                     zorder=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
        ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([]); frame(ax2)
        ax2.set_xlim(-1.6, 1.6); ax2.set_ylim(-1.6, 1.6)
        ax2.text(0.5, -0.06, tag, transform=ax2.transAxes, ha="center", va="top", fontsize=8)
    lm.save(fig, __file__, "ch04_quadratic_zoo")


def fcub(x, y):
    return x**3 + y**3 - 3*x*y


def fig_critical():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.85))
    s = np.linspace(-1.2, 1.8, 181); X, Y = np.meshgrid(s, s)
    Z = fcub(X, Y)
    # (a) surface
    ax = fig.add_axes([-0.04, 0.0, 0.50, 1.0], projection="3d")
    ax.computed_zorder = False
    rr, tt = np.meshgrid(np.linspace(0, 1.2, 40), np.linspace(0, 2*np.pi, 121))
    PX, PY = 0.5 + rr*np.cos(tt), 0.5 + rr*np.sin(tt)
    ax.plot_surface(PX, PY, fcub(PX, PY), cmap=TERRAIN, rstride=1, cstride=2, lw=0.1,
                    edgecolor=(1, 1, 1, 0.3), vmin=-2.0, vmax=3.6)
    ax.scatter([0, 1], [0, 1], [0.05, -0.95], s=14, color=[lm.CORAL, lm.GREEN], depthshade=False, zorder=10)
    ax.text(-0.55, -0.35, 0.2, "saddle", color=lm.CORAL, fontsize=7.5, zorder=11, ha="center")
    ax.text(1.05, 1.3, -0.5, "minimum", color=lm.GREEN, fontsize=7.5, zorder=11, ha="center")
    clean3d(ax); ax.set_zlim(-1.2, 3.6)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([-1, 0, 1, 2, 3])
    ax.set_xlabel("$x$", fontsize=8, labelpad=-8); ax.set_ylabel("$y$", fontsize=8, labelpad=-8)
    ax.view_init(elev=40, azim=-118); ax.set_box_aspect((1, 1, 0.7), zoom=1.0)
    fig.text(0.02, 0.97, r"(a) $f(x,y)=x^3+y^3-3xy$", fontsize=8.5, va="top")
    # (b) contours with quadratic models
    ax = fig.add_axes([0.53, 0.12, 0.44, 0.78])
    levels = np.array([-0.9, -0.7, -0.45, -0.2, 0.0, 0.25, 0.6, 1.0, 1.6, 2.4, 3.4, 4.6])
    ax.contourf(X, Y, Z, levels=np.concatenate([[-1.01], levels, [12]]), cmap=TERRAIN, alpha=0.4)
    ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=0.55, negative_linestyles='solid')
    # quadratic models, drawn in discs of radius r around each point
    for (cx, cy, Hm, f0, col, r) in [(0, 0, np.array([[0, -3], [-3, 0.]]), 0.0, lm.CORAL, 0.55),
                                     (1, 1, np.array([[6, -3], [-3, 6.]]), -1.0, lm.GREEN, 0.5)]:
        hx, hy = X - cx, Y - cy
        Q = f0 + 0.5*(Hm[0, 0]*hx**2 + 2*Hm[0, 1]*hx*hy + Hm[1, 1]*hy**2)
        Q = np.where(hx**2 + hy**2 < r**2, Q, np.nan)
        ax.contour(X, Y, Q, levels=levels, colors=col, linewidths=1.0, linestyles=[(0, (2.5, 1.5))])
        lam, V = np.linalg.eigh(Hm)
        for k in range(2):
            v = V[:, k] * (1 if V[0, k] > 0 else -1)
            arrow(ax, (cx, cy), (cx + 0.42*v[0], cy + 0.42*v[1]), lm.INK, lw=1.0, z=8, hw=0.18, hl=0.35)
        ax.plot([cx], [cy], "o", ms=4.5, color=col, mec="white", mew=0.7, zorder=9)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
    ax.text(-0.95, 0.55, "saddle at $(0,0)$\neigenvalues $-3,\\ 3$", fontsize=7.5, color=lm.CORAL,
            ha="left", bbox=bb, zorder=10)
    ax.text(0.2, -0.95, "minimum at $(1,1)$\neigenvalues $3,\\ 9$", fontsize=7.5, color=lm.GREEN,
            ha="left", bbox=bb, zorder=10)
    ax.set_aspect("equal"); ax.set_xlim(-1.2, 1.8); ax.set_ylim(-1.2, 1.8)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
    fig.text(0.53, 0.97, "(b) contours (solid) and quadratic models (dashed)", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch04_critical_points")


def fig_linefit():
    x = np.array([0, 1, 2, 3.]); y = np.array([1, 3, 4, 6.])
    Xd = np.c_[x, np.ones(4)]
    H = 2/4*Xd.T@Xd
    wstar = np.linalg.lstsq(Xd, y, rcond=None)[0]
    Lmin = np.mean((Xd@wstar - y)**2)
    lam, V = np.linalg.eigh(H)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.6),
                            gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    w = np.linspace(0.2, 3.0, 241); b = np.linspace(-1.2, 3.4, 241)
    W, B = np.meshgrid(w, b)
    L = ((W[..., None]*x + B[..., None] - y)**2).mean(-1)
    lv = Lmin + np.array([0.1, 0.3, 0.6, 1.0, 1.6, 2.4, 3.4])
    ax.contourf(W, B, L, levels=np.concatenate([[0], lv, [50]]), cmap=TERRAIN.reversed(), alpha=0.35)
    ax.contour(W, B, L, levels=lv, colors=lm.ACCENT, linewidths=0.5)
    cols = [lm.BLUE, lm.CORAL]
    for k in range(2):
        v = V[:, k] * (1 if V[0, k] > 0 else -1)
        # semi-axis of the contour L = Lmin + 1: sqrt(2/lambda)
        ln = np.sqrt(2*1.0/lam[k])
        arrow(ax, tuple(wstar), tuple(wstar + ln*v), cols[k], lw=1.4, z=8, hw=0.22, hl=0.4)
    ax.plot(*wstar, "o", ms=3.5, color=lm.INK, zorder=9)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=0.8)
    ax.text(0.3, -0.95, f"$\\lambda={lam[0]:.2f}$: gentle", color=lm.BLUE, fontsize=7.5, bbox=bb)
    ax.text(1.75, 2.75, f"$\\lambda={lam[1]:.2f}$:\nsteep", color=lm.CORAL, fontsize=7.5, bbox=bb)
    ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=0)
    ax.set_xlim(0.2, 3.0); ax.set_ylim(-1.2, 3.4); ax.set_aspect("equal")
    ax.set_title("(a) loss contours", loc="left", fontsize=8.5)
    ax = axs[1]
    t = np.linspace(-1.5, 1.5, 200)
    for k in range(2):
        v = V[:, k]
        Lt = ((((wstar[0] + t[:, None]*v[0])*x + wstar[1] + t[:, None]*v[1]) - y)**2).mean(-1)
        ax.plot(t, Lt, color=cols[k], lw=1.8)
    ax.text(0, 3.3, "across the\nvalley", color=lm.CORAL, fontsize=7.5, ha="center", va="bottom")
    ax.text(0.72, 1.0, "along the\nvalley", color=lm.BLUE, fontsize=7.5, va="bottom")
    ax.set_ylim(0, 5); ax.set_xlim(-1.5, 1.5)
    ax.set_xlabel("distance $t$ from the minimum", labelpad=1)
    ax.set_ylabel("loss", labelpad=1)
    ax.set_title("(b) slices along the eigenvectors", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch04_line_fit_hessian")


def fig_degenerate():
    fig, ax = lm.figure("margin", aspect=0.9)
    x = np.linspace(-1.15, 1.15, 200)
    ax.axhline(0, color="#BBBBBB", lw=0.5); ax.axvline(0, color="#BBBBBB", lw=0.5)
    ax.plot(x, x**4, color=lm.GREEN, lw=1.5)
    ax.plot(x, x**3, color=lm.GOLD, lw=1.5, ls=(0, (3, 1.5)))
    ax.plot(x, -x**4, color=lm.BLUE, lw=1.5)
    ax.text(-0.72, 1.1, "$x^4$: min", color=lm.GREEN, fontsize=7.5)
    ax.text(0.2, -0.75, "$x^3$:\nneither", color=lm.GOLD, fontsize=7.5)
    ax.text(-0.72, -1.3, "$-x^4$: max", color=lm.BLUE, fontsize=7.5)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.5, 1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    lm.save(fig, __file__, "ch04_degenerate")


if __name__ == "__main__":
    fig_directional()
    fig_zoo()
    fig_critical()
    fig_linefit()
    fig_degenerate()
