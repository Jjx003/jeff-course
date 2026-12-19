"""The two cases of an inequality constraint, and the sign that separates real optima from fakes."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, TERRAIN, FEAS, arrow, label, white_halo
from matplotlib.patches import Circle

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.6))
g = np.linspace(-1.6, 2.4, 400)
X, Y = np.meshgrid(g, g)
inside = np.array([0.35, 0.25]); outside = np.array([2.0, 1.0])
cases = [(inside, "(a) inside: constraint slack"),
         (outside, "(b) on the edge: active"),
         (inside, "(c) a fake: wrong sign")]
for ax, (a, title) in zip(axes, cases):
    F = (X - a[0]) ** 2 + (Y - a[1]) ** 2
    ax.add_patch(Circle((0, 0), 1, facecolor=FEAS, edgecolor=lm.GREEN, lw=1.4, zorder=1))
    ax.contour(X, Y, F, levels=np.array([0.05, 0.2, 0.45, 0.8, 1.25, 1.8, 2.45, 3.2, 4.05, 5.0]),
               colors=[lm.ACCENT], linewidths=0.6, alpha=0.55, zorder=2)
    ax.plot(*a, marker="*", color=lm.INK, ms=7, zorder=6)
    ax.set_xlim(-1.15, 2.3); ax.set_ylim(-1.45, 1.5); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.text(-0.5, -0.62, "feasible\n$g\\leq 0$", fontsize=7, color="#1f6e37", ha="center")

ax = axes[0]
white_halo(label(ax, (0.75, -1.3), r"$\nabla f(\mathbf{a})=\mathbf{0}$, so $\mu=0$", size=7.5))
ax = axes[1]
p = outside / np.sqrt(5)
gf = 2 * (p - outside)
arrow(ax, p, p - 0.3 * gf, lm.CORAL)
arrow(ax, p, p + 0.55 * p, lm.PURPLE)
ax.plot(*p, "o", color=lm.GOLD, mec="white", ms=6.5, zorder=7)
white_halo(label(ax, (1.55, 0.25), r"$-\nabla f$", color=lm.CORAL, size=8))
white_halo(label(ax, (0.95, 1.12), r"$\nabla g$", color=lm.PURPLE, size=8))
white_halo(label(ax, (0.75, -1.3), r"$\mu=\sqrt{5}-1\approx1.24>0$", size=7.5))
ax = axes[2]
p = inside / np.linalg.norm(inside)
gf = 2 * (p - inside)
arrow(ax, p, p - 0.9 * gf, lm.CORAL)
arrow(ax, p, p + 0.55 * p, lm.PURPLE)
ax.plot(*p, "o", color="white", mec=lm.CORAL, ms=6, mew=1.3, zorder=7)
white_halo(label(ax, (-0.15, 0.62), r"$-\nabla f$", color=lm.CORAL, size=8))
white_halo(label(ax, (1.6, 0.9), r"$\nabla g$", color=lm.PURPLE, size=8))
white_halo(label(ax, (0.75, -1.3), r"$\mu=\|\mathbf{a}\|-1\approx-0.57<0$", size=7.5))
lm.save(fig, __file__, "ch06_kkt_cases")
