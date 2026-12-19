"""Shared helpers for Chapter 5 figure scripts (imported, produces no figure)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="6C3483")

# Soft terrain (low = pale, high = accent), the same family as Chapters 2 and 4.
TERRAIN = LinearSegmentedColormap.from_list(
    "lm_terrain", ["#FBFAFD", "#E9E1F1", "#D2C1E2", "#B39BCB", "#8A63A8", "#6C3483"])

# Method colours used in every figure of the chapter.
C_GD = lm.CORAL
C_HB = lm.BLUE
C_NAG = lm.GREEN
C_NEWTON = lm.GOLD

# ---- the running example: fit y = w x + b to four points (Chapters 2 and 4) ----
XS = np.array([0., 1., 2., 3.])
YS = np.array([1., 3., 4., 6.])
H_LF = np.array([[7., 3.], [3., 2.]])
THETA_STAR = np.array([1.6, 1.1])
L_STAR = 0.05


def loss_lf(w, b):
    w = np.asarray(w, float); b = np.asarray(b, float)
    r = w[..., None]*XS + b[..., None] - YS
    return np.mean(r**2, axis=-1)


def grad_lf(t):
    r = t[0]*XS + t[1] - YS
    return np.array([2*np.mean(r*XS), 2*np.mean(r)])


def gd(grad, t0, eta, steps):
    t = np.array(t0, float); out = [t.copy()]
    for _ in range(steps):
        t = t - eta*grad(t); out.append(t.copy())
    return np.array(out)


def heavy_ball(grad, t0, eta, beta, steps):
    t = np.array(t0, float); v = np.zeros_like(t); out = [t.copy()]
    for _ in range(steps):
        v = beta*v - eta*grad(t); t = t + v; out.append(t.copy())
    return np.array(out)


def nesterov(grad, t0, eta, beta, steps):
    t = np.array(t0, float); v = np.zeros_like(t); out = [t.copy()]
    for _ in range(steps):
        v = beta*v - eta*grad(t + beta*v); t = t + v; out.append(t.copy())
    return np.array(out)


def frame(ax, color="#BBBBBB"):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(0.5)


def terrain(ax, X, Y, Z, levels, fill_levels=None, lw=0.45, alpha=0.9):
    fl = fill_levels if fill_levels is not None else 60
    ax.contourf(X, Y, Z, levels=fl, cmap=TERRAIN, alpha=alpha, zorder=0)
    ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=lw, alpha=0.55, zorder=1)


def path(ax, P, color, lw=1.2, ms=2.6, z=5, label=None, every=1, alpha=1.0, mew=0.4):
    ax.plot(P[:, 0], P[:, 1], "-", color=color, lw=lw, zorder=z, alpha=alpha,
            solid_joinstyle="round")
    ax.plot(P[::every, 0], P[::every, 1], "o", color=color, ms=ms, zorder=z + 1,
            mec="white", mew=mew, alpha=alpha)


def star(ax, xy, z=8, s=60):
    ax.scatter([xy[0]], [xy[1]], marker="*", s=s, color="white", edgecolor=lm.INK,
               linewidth=0.7, zorder=z)


def start(ax, xy, color=lm.INK, z=8):
    ax.plot([xy[0]], [xy[1]], "o", ms=4.2, mfc="white", mec=color, mew=1.1, zorder=z)


def arrow(ax, s, e, color, lw=1.3, hw=0.25, hl=0.45, z=6, alpha=1.0):
    ax.annotate("", xy=e, xytext=s,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0, alpha=alpha),
                zorder=z)


def lf_grid(wlim=(-0.6, 3.4), blim=(-1.4, 2.4), n=300):
    w = np.linspace(*wlim, n); b = np.linspace(*blim, n)
    W, B = np.meshgrid(w, b)
    return W, B, loss_lf(W, B)


def panel_label(fig_or_ax, x, y, text, **kw):
    fig_or_ax.text(x, y, text, fontsize=8.5, va="top", **kw)
