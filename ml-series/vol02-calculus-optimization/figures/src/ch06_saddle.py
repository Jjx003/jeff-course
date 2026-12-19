"""The Lagrangian of 'minimise x^2 subject to x = 1' is a saddle, not a bowl."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, TERRAIN, clean3d, label, white_halo
from matplotlib.colors import TwoSlopeNorm

L = lambda x, l: x ** 2 + l * (x - 1)
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.7))
ax = fig.add_axes([-0.02, 0.0, 0.5, 1.0], projection="3d")
x = np.linspace(-0.5, 2.5, 70); l = np.linspace(-5, 1, 70)
X, Lm = np.meshgrid(x, l)
Z = L(X, Lm)
ax.plot_surface(X, Lm, Z, cmap=lm.cmap("diverging"), norm=TwoSlopeNorm(1, -6, 8),
                rcount=45, ccount=45, linewidth=0.15, edgecolor=(1, 1, 1, 0.35), alpha=0.95)
ax.computed_zorder = False
ax.plot(x, -2 + 0 * x, L(x, -2), color=lm.GREEN, lw=2, zorder=10)
ax.plot(1 + 0 * l, l, L(1, l), color=lm.CORAL, lw=2, zorder=10)
ax.scatter([1], [-2], [1], color=lm.GOLD, s=30, edgecolor="white", zorder=12, depthshade=False)
ax.set_xlabel("$x$", labelpad=-9); ax.set_ylabel(r"$\lambda$", labelpad=-9)
ax.view_init(elev=24, azim=-128)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_pane_color((1, 1, 1, 0)); axis._axinfo["grid"]["color"] = (1, 1, 1, 0)
ax.set_xticks([0, 1, 2]); ax.set_yticks([-4, -2, 0]); ax.set_zticks([])
ax.set_yticklabels(["$-4$", "$-2$", "$0$"])
ax.tick_params(labelsize=6.5, pad=-4)
ax.set_box_aspect((1, 1, 0.7))
fig.text(0.03, 0.92, r"(a) $\mathcal{L}(x,\lambda)=x^2+\lambda(x-1)$", fontsize=9)

bx = fig.add_axes([0.58, 0.16, 0.4, 0.72])
g = np.linspace(-0.5, 2.5, 300); h = np.linspace(-5, 1, 300)
G, H = np.meshgrid(g, h)
cf = bx.contourf(G, H, L(G, H), levels=np.linspace(-10, 10, 21), cmap=lm.cmap("diverging"),
                 norm=TwoSlopeNorm(1, -10, 10), alpha=0.75)
bx.contour(G, H, L(G, H), levels=np.linspace(-10, 10, 21), colors="white", linewidths=0.5)
bx.contour(G, H, L(G, H), levels=[1], colors=[lm.INK], linewidths=0.8, linestyles="--")
bx.axhline(-2, color=lm.GREEN, lw=1.8)
bx.axvline(1, color=lm.CORAL, lw=1.8)
bx.plot(1, -2, "o", color=lm.GOLD, mec="white", ms=7, zorder=5)
white_halo(label(bx, (1.12, -2.45), "saddle $(1,-2)$", size=7.5, ha="left"))
white_halo(label(bx, (-0.42, -1.65), r"fix $\lambda$: a bowl in $x$", color="#1f6e37", size=7.5, ha="left"))
white_halo(label(bx, (1.08, 0.55), r"fix $x$: a straight" "\n" r"line in $\lambda$", color="#a33a1c", size=7.5, ha="left", va="top"))
bx.set_xlabel("$x$"); bx.set_ylabel(r"$\lambda$")
bx.set_title("(b) contours, from above", fontsize=9, loc="left")
lm.save(fig, __file__, "ch06_saddle")
