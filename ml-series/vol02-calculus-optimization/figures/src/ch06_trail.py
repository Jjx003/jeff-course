"""Hook figure: the highest point of a trail is where the trail grazes a contour."""
import numpy as np
from ch06_common import lm, TERRAIN, clean3d, label, white_halo
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def hill(x, y):
    return np.exp(-((x - 0.2) ** 2 / 1.8 + (y - 0.35) ** 2 / 0.8))


def trail(t):            # a gently curving path, parametrised by x = t
    return t, -0.55 + 0.16 * t ** 2 - 0.15 * t


t = np.linspace(-2.2, 2.2, 2001)
tx, ty = trail(t)
th = hill(tx, ty)
k = np.argmax(th)
px, py, ph = tx[k], ty[k], th[k]
print("highest point on trail", px, py, ph)

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.65))
# (a) 3-D view
ax = fig.add_axes([0.0, 0.0, 0.5, 0.98], projection="3d")
g = np.linspace(-2.2, 2.2, 90)
X, Y = np.meshgrid(g, g)
Z = hill(X, Y)
ax.plot_surface(X, Y, Z, cmap=TERRAIN, linewidth=0, antialiased=True,
                rcount=70, ccount=70, alpha=0.9, vmin=-0.15, vmax=1.05)
ax.plot(tx, ty, th + 0.012, color=lm.CORAL, lw=2.0, zorder=10)
ax.plot(tx, ty, 0 * th, color=lm.CORAL, lw=0.9, ls=(0, (2, 2)), alpha=0.7)
ax.scatter([px], [py], [ph + 0.02], color=lm.GOLD, s=34, edgecolor="white",
           linewidth=0.8, zorder=12, depthshade=False)
ax.scatter([0.2], [0.35], [1.02], color=lm.INK, marker="^", s=26, zorder=12,
           depthshade=False)
ax.text(0.2, 0.35, 1.14, "summit", fontsize=7.5, ha="center")
ax.computed_zorder = False
ax.view_init(elev=30, azim=-70)
ax.set_box_aspect((1, 1, 0.55))
clean3d(ax)
ax.set_zlim(0, 1.05)
from mpl_toolkits.mplot3d import proj3d
fig.canvas.draw()
x2, y2, _ = proj3d.proj_transform(px, py, ph, ax.get_proj())
ax.annotate("highest point\non the trail", xy=(x2, y2), xytext=(x2 - 0.055, y2 + 0.04),
            fontsize=7.5, color="#8a6100", ha="right",
            arrowprops=dict(arrowstyle="-|>", color="#8a6100", lw=0.8, shrinkB=3))
fig.text(0.03, 0.93, "(a) the hill and the trail", fontsize=9)

# (b) contour view
ax2 = fig.add_axes([0.56, 0.1, 0.42, 0.78])
G = np.linspace(-2.2, 2.2, 400)
X2, Y2 = np.meshgrid(G, G)
Z2 = hill(X2, Y2)
levels = np.linspace(0.05, 0.95, 10)
ax2.contourf(X2, Y2, Z2, levels=np.r_[0, levels, 1.01], cmap=TERRAIN, vmin=-0.15, vmax=1.05, alpha=0.85)
ax2.contour(X2, Y2, Z2, levels=levels, colors="white", linewidths=0.5, alpha=0.8)
# contour through the highest trail point
cs = ax2.contour(X2, Y2, Z2, levels=[ph], colors=[lm.GOLD], linewidths=1.6)
ax2.plot(tx, ty, color=lm.CORAL, lw=2.0)
ax2.plot([px], [py], "o", color=lm.GOLD, ms=6, mec="white", mew=0.9, zorder=10)
ax2.plot([0.2], [0.35], "^", color=lm.INK, ms=5)
white_halo(label(ax2, (0.2, 0.62), "summit", size=7.5))
white_halo(label(ax2, (1.45, -1.25), "trail", color=lm.CORAL, size=8))
t1 = label(ax2, (-1.05, 1.55), "contour through the\ntrail's highest point", color="#8a6100", size=7.5)
white_halo(t1)
lm.annotate(ax2, "", xy=(-1.0, 0.75), xytext=(-1.05, 1.3), color="#8a6100")
lm.annotate(ax2, "trail just grazes\nthe contour here", xy=(px, py - 0.04), xytext=(0.9, -1.95),
            color=lm.INK)
ax2.set_xlim(-2.2, 2.2); ax2.set_ylim(-2.2, 2.2)
ax2.set_aspect("equal")
ax2.set_xticks([]); ax2.set_yticks([])
for s in ax2.spines.values():
    s.set_visible(False)
ax2.set_title("(b) seen from above", fontsize=9, loc="left")
lm.save(fig, __file__, "ch06_trail")
