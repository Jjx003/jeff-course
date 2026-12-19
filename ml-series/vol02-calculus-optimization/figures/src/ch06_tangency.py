"""Tangency: along the circle, the downhill direction has a sliding part unless the gradients align."""
import numpy as np
import matplotlib.pyplot as plt
from ch06_common import lm, TERRAIN, A, arrow, label, white_halo

f = lambda x, y: (x - A[0]) ** 2 + (y - A[1]) ** 2
fth = lambda th: 6 - 4 * np.cos(th) - 2 * np.sin(th)
thstar = np.arctan2(1, 2)
angles = [thstar, np.radians(95), np.radians(160), thstar + np.pi, np.radians(290)]
names = ["P$_1$", "P$_2$", "P$_3$", "P$_4$", "P$_5$"]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 3.0),
                             gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.22))
g = np.linspace(-1.9, 2.6, 400)
X, Y = np.meshgrid(g, g)
ax.contourf(X, Y, f(X, Y), levels=np.linspace(0, 20, 21), cmap=TERRAIN.reversed(), alpha=0.35)
ax.contour(X, Y, f(X, Y), levels=np.linspace(0.5, 20, 16), colors="white", linewidths=0.6)
c = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(c), np.sin(c), color=lm.INK, lw=1.4)
ax.plot(*A, marker="*", color=lm.INK, ms=8)
white_halo(label(ax, A + np.array([0.0, 0.22]), r"$\mathbf{a}$", size=9))
sc = 0.13
labpos = {0: (1.17, 0.22), 1: (-0.3, 1.22), 2: (-1.25, 0.05), 3: (-0.62, -0.72), 4: (0.55, -1.05)}
for i_, (th, nm) in enumerate(zip(angles, names)):
    p = np.array([np.cos(th), np.sin(th)])
    gf = 2 * (p - A)                  # grad f
    d = -gf * sc                      # downhill wish, scaled for display
    n = p                             # unit outward normal (grad g / 2)
    tang = d - (d @ n) * n            # sliding part
    arrow(ax, p, p + 0.42 * n, lm.PURPLE, lw=1.3)
    arrow(ax, p, p + d, lm.CORAL, lw=1.5)
    if np.linalg.norm(tang) > 1e-3:
        arrow(ax, p, p + tang, lm.GOLD, lw=1.8, hw=0.3)
    ax.plot(*p, "o", color="white", mec=lm.INK, ms=4.5, mew=0.9, zorder=8)
    white_halo(label(ax, labpos[i_], nm, size=7.5))
ax.set_xlim(-1.9, 2.5); ax.set_ylim(-1.95, 1.6)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) on the circle $x^2+y^2=1$", fontsize=9, loc="left")
# legend-like key
for i, (col, txt, x0, ky) in enumerate([(lm.CORAL, r"$-\nabla f$ (downhill)", -1.85, -1.52),
                                (lm.GOLD, "sliding part", 0.75, -1.52),
                                (lm.PURPLE, r"$\nabla h$ (outward normal)", -1.85, -1.82)]):
    arrow(ax, (x0, ky), (x0 + 0.3, ky), col, lw=1.5)
    label(ax, (x0 + 0.37, ky), txt, size=7, ha="left")

th = np.linspace(0, 2 * np.pi, 400)
bx.plot(np.degrees(th), fth(th), color=lm.ACCENT, lw=1.8)
for a_, nm in zip(angles, names):
    a_ = a_ % (2 * np.pi)
    bx.plot(np.degrees(a_), fth(a_), "o", color="white", mec=lm.INK, ms=4.5, mew=0.9, zorder=5)
    dy = 0.85 if nm not in ("P$_1$",) else -1.0
    bx.text(np.degrees(a_), fth(a_) + dy, nm, ha="center", fontsize=7.5)
bx.axhline(fth(thstar), color=lm.GRAY, lw=0.6, ls=":")
bx.axhline(fth(thstar + np.pi), color=lm.GRAY, lw=0.6, ls=":")
bx.text(360, fth(thstar) + 0.25, "minimum: slope 0", ha="right", fontsize=7.5, color=lm.GREEN)
bx.text(232, fth(thstar + np.pi) + 0.2, "maximum:\nslope 0", ha="left", fontsize=7.5, color=lm.CORAL)
bx.set_xlim(0, 360); bx.set_xticks([0, 90, 180, 270, 360])
bx.set_ylim(0, 12)
bx.set_xlabel(r"position on the circle, angle $\theta$ (degrees)")
bx.set_ylabel(r"$f$ along the circle")
bx.set_title(r"(b) $f$ as you walk around the circle", fontsize=9, loc="left")
lm.save(fig, __file__, "ch06_tangency")
