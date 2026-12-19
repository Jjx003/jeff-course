"""Two constraints in 3-D: the gradient of f lies in the plane spanned by the two normals."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm
from mpl_toolkits.mplot3d import proj3d

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.4))
ax = fig.add_axes([0, 0, 1, 1], projection="3d")
ax.computed_zorder = False
# sphere wireframe
u = np.linspace(0, 2 * np.pi, 60); v = np.linspace(0, np.pi, 30)
Xs = np.outer(np.cos(u), np.sin(v)); Ys = np.outer(np.sin(u), np.sin(v)); Zs = np.outer(np.ones_like(u), np.cos(v))
ax.plot_surface(Xs, Ys, Zs, color=lm.PURPLE, alpha=0.07, linewidth=0, zorder=1)
ax.plot_wireframe(Xs, Ys, Zs, color=lm.PURPLE, alpha=0.12, linewidth=0.4, rstride=3, cstride=3, zorder=1)
# plane x+y+z=0 patch
n = np.array([1, 0, 1]) / np.sqrt(2)
e1 = np.array([0, 1, 0]); e2 = np.cross(n, e1)
s = np.linspace(-1.35, 1.35, 2)
S, T = np.meshgrid(s, s)
P = S[..., None] * e1 + T[..., None] * e2
ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], color=lm.BLUE, alpha=0.12, linewidth=0, zorder=2)
# intersection circle
c = np.linspace(0, 2 * np.pi, 300)
C = np.cos(c)[:, None] * e1 + np.sin(c)[:, None] * e2
ax.plot(C[:, 0], C[:, 1], C[:, 2], color=lm.INK, lw=1.8, zorder=5)
xs = np.array([-1, 0, 1]) / np.sqrt(2)
tvec = np.cross(n, xs)          # tangent to the circle at xs
def arr(v, col, scale=0.75, lw=2.0):
    ax.quiver(*xs, *(scale * v), color=col, lw=lw, arrow_length_ratio=0.18, zorder=10)
# plane spanned by the normals (through xs), drawn as a small parallelogram
a = np.linspace(-0.35, 0.95, 2); b = np.linspace(-0.65, 0.65, 2)
Aa, Bb = np.meshgrid(a, b)
Q = xs + Aa[..., None] * xs + Bb[..., None] * n
ax.plot_surface(Q[..., 0], Q[..., 1], Q[..., 2], color=lm.GOLD, alpha=0.22, linewidth=0, zorder=6)
arr(xs, lm.PURPLE); arr(n, lm.BLUE)
arr(np.array([0, 0, 1.0]), lm.CORAL)
arr(tvec, lm.GREEN, scale=0.6, lw=1.6)
ax.scatter(*xs, color=lm.GOLD, s=28, edgecolor="white", zorder=12, depthshade=False)
ax.view_init(elev=16, azim=-28)
ax.set_box_aspect((2.2, 2.2, 2.75))
lim = 1.1
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-1.0, 1.75)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_pane_color((1, 1, 1, 0)); axis._axinfo["grid"]["color"] = (1, 1, 1, 0)
    axis.line.set_color((1, 1, 1, 0))
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.canvas.draw()
def put(p3, text, col, dx=0.0, dy=0.0, **kw):
    x2, y2, _ = proj3d.proj_transform(*p3, ax.get_proj())
    ax.text2D(x2 + dx, y2 + dy, text, color=col, fontsize=8, **kw)
put(xs + 0.75 * np.array([0, 0, 1.0]), r"$\nabla f$", lm.CORAL, 0.004, 0.0, ha="left")
put(xs + 0.75 * xs, r"$\nabla h_1$ (sphere)", lm.PURPLE, -0.004, 0.003, ha="right")
put(xs + 0.75 * n, r"$\nabla h_2$ (plane)", lm.BLUE, 0.006, -0.004, ha="left")
put(xs + 0.6 * tvec, "tangent to\nthe circle", lm.GREEN, 0.004, -0.012, ha="left", va="top")
put(-xs, "feasible set: a circle", lm.INK, 0.0, -0.006, ha="center", va="top")
put(xs + 0.95 * xs - 0.65 * n, "plane spanned\nby the normals", "#8a6100", -0.004, 0.0, ha="right", va="center")
lm.save(fig, __file__, "ch06_two_constraints")
