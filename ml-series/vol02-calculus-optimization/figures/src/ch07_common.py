"""Shared helpers for Chapter 7 figure scripts (imported; produces no figure)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
from matplotlib.colors import LinearSegmentedColormap

lm.setup(accent="6C3483")

# Soft terrain (low = pale, high = accent), as in Chapters 2, 4 and 5.
TERRAIN = LinearSegmentedColormap.from_list(
    "lm_terrain", ["#FBFAFD", "#E9E1F1", "#D2C1E2", "#B39BCB", "#8A63A8", "#6C3483"])

# Method colours used throughout the chapter.
C_GD = lm.INK        # exact (full-batch) gradient descent
C_SGD = lm.CORAL     # stochastic gradient descent
C_MB = lm.BLUE       # minibatch
C_ADA = lm.GREEN
C_RMS = lm.GOLD
C_ADAM = lm.PURPLE

# ---- running example: fit y = w x + b to four points (Chapters 2, 4, 5) ----
XS = np.array([0., 1., 2., 3.])
YS = np.array([1., 3., 4., 6.])
THETA_STAR = np.array([1.6, 1.1])
L_STAR = 0.05
PT_COLORS = [lm.BLUE, lm.GREEN, lm.GOLD, lm.CORAL]


def loss_lf(w, b):
    w = np.asarray(w, float); b = np.asarray(b, float)
    r = w[..., None]*XS + b[..., None] - YS
    return np.mean(r**2, axis=-1)


def grad_lf(t):
    r = t[0]*XS + t[1] - YS
    return np.array([2*np.mean(r*XS), 2*np.mean(r)])


def grad_n(t, n):
    """Gradient of the single-example loss (w x_n + b - y_n)^2."""
    r = t[0]*XS[n] + t[1] - YS[n]
    return np.array([2*r*XS[n], 2*r])


def frame(ax, color="#BBBBBB"):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(0.5)


def terrain(ax, X, Y, Z, levels, fill_levels=None, lw=0.45, alpha=0.9):
    fl = fill_levels if fill_levels is not None else 60
    ax.contourf(X, Y, Z, levels=fl, cmap=TERRAIN, alpha=alpha, zorder=0)
    ax.contour(X, Y, Z, levels=levels, colors=lm.ACCENT, linewidths=lw, alpha=0.55, zorder=1)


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


def ptitle(fig, x, y, text, **kw):
    fig.text(x, y, text, fontsize=8.5, va="top", **kw)


def make_regression(N=10_000, D=20, noise=0.5, seed=0):
    """Synthetic linear-regression data with feature scales from 1 down to 1/3."""
    rng = np.random.default_rng(seed)
    scales = np.linspace(1.0, 1/3, D)
    X = rng.standard_normal((N, D)) * scales
    w_true = rng.standard_normal(D)
    y = X @ w_true + noise*rng.standard_normal(N)
    return X, y
