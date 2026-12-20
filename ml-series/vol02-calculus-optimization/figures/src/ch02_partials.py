"""Chapter 2: partial derivatives as slopes of slices through a surface."""
import numpy as np
import matplotlib.pyplot as plt
from ch02_common import lm, TERRAIN, hill, hill_grad, clean3d

x0, y0 = 1.6, 0.0
z0 = hill(x0, y0)
gx, gy = hill_grad(x0, y0)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.6))
# (a) surface with the two slicing planes
ax = fig.add_axes([-0.05, -0.08, 0.52, 1.1], projection="3d", computed_zorder=False)
xs = np.linspace(-0.5, 3.2, 90); ys = np.linspace(-2.0, 2.2, 90)
X, Y = np.meshgrid(xs, ys)
Z = hill(X, Y)
ax.plot_surface(X, Y, Z, cmap=TERRAIN, rstride=2, cstride=2, lw=0.1,
                edgecolor=(1, 1, 1, 0.2), alpha=0.55, vmin=-0.6, vmax=3.2)
# slicing planes (very faint)
zz = np.linspace(0, 3.1, 2)
PX, PZ = np.meshgrid(xs, zz)
ax.plot_surface(PX, np.full_like(PX, y0), PZ, color=lm.CORAL, alpha=0.10, lw=0)
PY, PZ2 = np.meshgrid(ys, zz)
ax.plot_surface(np.full_like(PY, x0), PY, PZ2, color=lm.BLUE, alpha=0.10, lw=0)
# slice curves
ax.plot(xs, np.full_like(xs, y0), hill(xs, y0), color=lm.CORAL, lw=2.0, zorder=10)
ax.plot(np.full_like(ys, x0), ys, hill(x0, ys), color=lm.BLUE, lw=2.0, zorder=10)
# tangent lines
t = np.linspace(-0.55, 0.55, 2)
ax.plot(x0 + t, np.full_like(t, y0), z0 + gx * t, color=lm.INK, lw=1.1, zorder=11)
ax.plot(np.full_like(t, x0), y0 + t, z0 + gy * t, color=lm.INK, lw=1.1, zorder=11)
ax.scatter([x0], [y0], [z0], s=26, edgecolor="white", linewidth=0.6, color=lm.INK, depthshade=False, zorder=12)
ax.text(x0 - 0.75, y0, z0 + 0.15, "$P$", fontsize=10, zorder=12)
clean3d(ax)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([-2, 0, 2]); ax.set_zticks([0, 1, 2, 3])
ax.set_xlabel("$x$", fontsize=8.5, labelpad=-8); ax.set_ylabel("$y$", fontsize=8.5, labelpad=-8)
ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_zlim(0, 3.1)
ax.view_init(elev=24, azim=-62)
ax.set_box_aspect((xs[-1] - xs[0], ys[-1] - ys[0], 2.6), zoom=1.05)
fig.text(0.0, 0.97, "(a) two vertical slices through $P$", fontsize=8.5, va="top")


def slice_panel(rect, var, s, f, slope, color, label, other):
    ax = fig.add_axes(rect)
    ax.plot(s, f, color=color, lw=1.8)
    c = x0 if var == "x" else y0
    tt = np.linspace(c - 0.7, c + 0.7, 2)
    ax.plot(tt, z0 + slope * (tt - c), color=lm.INK, lw=1.0)
    ax.plot([c], [z0], "o", ms=4, color=lm.INK)
    ax.set_xlabel(f"${var}$  (with ${other}$ held fixed)", labelpad=1)
    ax.set_ylim(0, 3.2); ax.set_yticks([0, 1, 2, 3])
    ax.text(0.97, 0.95, label, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=color)
    return ax


ax = slice_panel([0.53, 0.17, 0.2, 0.68], "x", xs, hill(xs, y0), gx, lm.CORAL,
                 f"slope $\\partial f/\\partial x\\approx{gx:.2f}$".replace("-", "{-}"), "y=0")
ax.set_ylabel("$f$", labelpad=1)
fig.text(0.50, 0.97, "(b) the $x$-slice", fontsize=8.5, va="top")
ax = slice_panel([0.80, 0.17, 0.2, 0.68], "y", ys, hill(x0, ys), gy, lm.BLUE,
                 f"slope $\\partial f/\\partial y\\approx{gy:.2f}$".replace("-", "{-}"), "x=1.6")
ax.set_xticks([-2, -1, 0, 1, 2])
fig.text(0.77, 0.97, "(c) the $y$-slice", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch02_slices")
