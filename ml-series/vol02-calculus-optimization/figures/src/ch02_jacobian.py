"""Chapter 2: the Jacobian as the local linear map of a nonlinear map.
The polar map (r, theta) -> (r cos theta, r sin theta) bends a grid; a tiny
cell maps to (almost) the parallelogram spanned by the Jacobian's columns."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from ch02_common import lm, arrow

r0, t0 = 1.5, np.pi / 3
dr, dt = 0.35, 0.30
J = np.array([[np.cos(t0), -r0 * np.sin(t0)], [np.sin(t0), r0 * np.cos(t0)]])
F = lambda r, t: (r * np.cos(t), r * np.sin(t))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
# (a) the input plane
ax = fig.add_axes([0.05, 0.15, 0.27, 0.72])
for r in np.arange(0.0, 2.51, 0.25):
    ax.plot([r, r], [0, np.pi / 2 + 0.3], color="#CFC4DC", lw=0.6)
for t in np.arange(0, np.pi / 2 + 0.31, np.pi / 12):
    ax.plot([0, 2.5], [t, t], color="#CFC4DC", lw=0.6)
cell = np.array([[r0, t0], [r0 + dr, t0], [r0 + dr, t0 + dt], [r0, t0 + dt]])
ax.add_patch(Polygon(cell, closed=True, fc=lm.GOLD, ec=lm.WARN, alpha=0.55, lw=1.0, zorder=3))
arrow(ax, (r0, t0), (r0 + dr, t0), lm.CORAL, lw=1.6, z=5)
arrow(ax, (r0, t0), (r0, t0 + dt), lm.BLUE, lw=1.6, z=5)
ax.plot(r0, t0, "o", ms=3.5, color=lm.INK, zorder=6)
ax.text(r0 + dr / 2, t0 - 0.13, r"$\Delta r$", color=lm.CORAL, fontsize=8, ha="center")
ax.text(r0 - 0.07, t0 + dt / 2, r"$\Delta\theta$", color=lm.BLUE, fontsize=8, ha="right", va="center")
ax.set_xlim(0, 2.5); ax.set_ylim(0, np.pi / 2 + 0.3)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, np.pi / 4, np.pi / 2])
ax.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$"])
ax.set_xlabel("$r$", labelpad=1); ax.set_ylabel(r"$\theta$", labelpad=0)
fig.text(0.0, 0.98, r"(a) input: the $(r,\theta)$ plane", fontsize=8.5, va="top")

# (b) the output plane
ax = fig.add_axes([0.38, 0.15, 0.27, 0.72])
tt = np.linspace(0, np.pi / 2 + 0.3, 100)
for r in np.arange(0.25, 2.51, 0.25):
    ax.plot(*F(r, tt), color="#CFC4DC", lw=0.6)
for t in np.arange(0, np.pi / 2 + 0.31, np.pi / 12):
    ax.plot(*F(np.array([0, 2.5]), t), color="#CFC4DC", lw=0.6)
edge = np.concatenate([
    np.column_stack(F(np.linspace(r0, r0 + dr, 20), np.full(20, t0))),
    np.column_stack(F(np.full(20, r0 + dr), np.linspace(t0, t0 + dt, 20))),
    np.column_stack(F(np.linspace(r0 + dr, r0, 20), np.full(20, t0 + dt))),
    np.column_stack(F(np.full(20, r0), np.linspace(t0 + dt, t0, 20)))])
ax.add_patch(Polygon(edge, closed=True, fc=lm.GOLD, ec=lm.WARN, alpha=0.55, lw=1.0, zorder=3))
p0 = np.array(F(r0, t0))
ax.plot(*p0, "o", ms=3.5, color=lm.INK, zorder=6)
ax.set_aspect("equal"); ax.set_xlim(-0.75, 2.6); ax.set_ylim(0, 2.6)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=0)
ax.add_patch(plt.Rectangle((0.2, 1.18), 1.0, 0.8, fill=False, ec=lm.GRAY, lw=0.7, ls="--"))
fig.text(0.36, 0.98, "(b) output: the grid bends", fontsize=8.5, va="top")

# (c) zoom: curved cell vs Jacobian parallelogram
ax = fig.add_axes([0.71, 0.15, 0.28, 0.72])
c1 = J[:, 0] * dr; c2 = J[:, 1] * dt
para = np.array([p0, p0 + c1, p0 + c1 + c2, p0 + c2])
ax.add_patch(Polygon(edge, closed=True, fc=lm.GOLD, ec=lm.WARN, alpha=0.45, lw=1.0, zorder=2))
ax.add_patch(Polygon(para, closed=True, fill=False, ec=lm.INK, lw=1.0, ls=(0, (3, 2)), zorder=3))
arrow(ax, p0, p0 + c1, lm.CORAL, lw=1.8, z=5)
arrow(ax, p0, p0 + c2, lm.BLUE, lw=1.8, z=5)
ax.plot(*p0, "o", ms=3.5, color=lm.INK, zorder=6)
ax.text(*(p0 + c1 * 0.45 + np.array([0.05, -0.03])), r"$\Delta r\,\mathbf{J}_{:,1}$", color=lm.CORAL, fontsize=8)
ax.text(*(p0 + c2 * 0.55 + np.array([-0.02, -0.09])), r"$\Delta\theta\,\mathbf{J}_{:,2}$", color=lm.BLUE, fontsize=8, ha="right")
ax.text(0.23, 1.93, "true image (curved)", color=lm.WARN, fontsize=7.5, ha="left", va="top")
ax.text(1.17, 1.93, "Jacobian\nparallelogram", color=lm.INK, fontsize=7.5, ha="right", va="top")
ax.set_aspect("equal")
ax.set_xlim(0.2, 1.2); ax.set_ylim(1.18, 1.98)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True); s.set_color(lm.GRAY); s.set_linewidth(0.7); s.set_linestyle("--")
fig.text(0.70, 0.98, "(c) zoomed in", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch02_jacobian_warp")
