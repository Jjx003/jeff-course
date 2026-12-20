"""Chapter 4: the Jacobian determinant as a local area-scaling factor
(Figure ch04_jacobian).

Map g(z) = (z1 + 0.5 sin(1.5 z2),  z2 + 0.25 z1^2 - 0.2).  Left: the z-plane
with a grid and a small square of side h at z0.  Right: the image grid, the
exact image of the square (its boundary pushed through g) and the
parallelogram spanned by h * (columns of the Jacobian at z0).  The printed
numbers compare the exact image area with |det J| h^2.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import lmstyle as lm

lm.setup(accent="C2185B")


def g(z1, z2):
    return z1 + 0.5 * np.sin(1.5 * z2), z2 + 0.25 * z1 ** 2 - 0.2


def J(z1, z2):
    return np.array([[1.0, 0.75 * np.cos(1.5 * z2)], [0.5 * z1, 1.0]])


z0 = np.array([-1.25, -0.3]); h = 0.45
Jz = J(*z0); det = np.linalg.det(Jz)
# exact image area of the square via the shoelace formula on a fine boundary
t = np.linspace(0, 1, 400)
sq = np.concatenate([np.stack([z0[0] + h * t, z0[1] + 0 * t], 1),
                     np.stack([z0[0] + h + 0 * t, z0[1] + h * t], 1),
                     np.stack([z0[0] + h * (1 - t), z0[1] + h + 0 * t], 1),
                     np.stack([z0[0] + 0 * t, z0[1] + h * (1 - t)], 1)])
im = np.stack(g(sq[:, 0], sq[:, 1]), 1)
area = 0.5 * abs(np.dot(im[:, 0], np.roll(im[:, 1], 1)) - np.dot(im[:, 1], np.roll(im[:, 0], 1)))
print(f"J = {Jz.round(3).tolist()}, det = {det:.3f}, exact area ratio = {area / h**2:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25),
                        gridspec_kw=dict(wspace=0.18))
s = np.linspace(-3.5, 2.5, 400)
for_x = z0[0] + h / 2 * np.arange(-10, 10); for_y = z0[1] + h / 2 * np.arange(-10, 10)
for ax, warp in zip(axs, [False, True]):
    for xs, ys in [(s, c + 0 * s) for c in for_y] + [(c + 0 * s, s) for c in for_x]:
        if True:
            if warp:
                xs, ys = g(xs, ys)
            ax.plot(xs, ys, color="#D5CDD2", lw=0.6, zorder=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

axs[0].add_patch(Polygon(sq, closed=True, fc=lm.ACCENT, alpha=0.35, ec=lm.ACCENT, lw=1.2))
axs[0].annotate("", xy=z0 + [h, 0], xytext=z0,
                arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=1.2))
axs[0].annotate("", xy=z0 + [0, h], xytext=z0,
                arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.2))
axs[0].text(z0[0] - 0.02, z0[1] - 0.2, "area $h^2$", fontsize=8, color=lm.ACCENT)
axs[0].set_xlim(-2.45, 0.45); axs[0].set_ylim(-1.35, 1.35)
axs[0].set_title("(a) $z$-space", fontsize=8.5, pad=2)

x0 = np.array(g(*z0))
axs[1].add_patch(Polygon(im, closed=True, fc=lm.ACCENT, alpha=0.35, ec=lm.ACCENT, lw=1.2))
par = np.array([x0, x0 + h * Jz[:, 0], x0 + h * Jz[:, 0] + h * Jz[:, 1], x0 + h * Jz[:, 1]])
axs[1].add_patch(Polygon(par, closed=True, fill=False, ec=lm.INK, lw=0.9, ls="--"))
axs[1].annotate("", xy=x0 + h * Jz[:, 0], xytext=x0,
                arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=1.2))
axs[1].annotate("", xy=x0 + h * Jz[:, 1], xytext=x0,
                arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=1.2))
axs[1].text(x0[0] + 0.25, x0[1] - 0.42, "$h\\,\\mathbf{j}_1$", fontsize=8, color=lm.BLUE,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.5))
axs[1].text(x0[0] - 0.2, x0[1] + 0.5, "$h\\,\\mathbf{j}_2$", fontsize=8, color=lm.GREEN)
lm.annotate(axs[1], f"area $\\approx |\\det \\mathbf{{J}}|\\, h^2$\n$= {det:.2f}\\, h^2$",
            xy=x0 + 0.6 * h * (Jz[:, 0] + Jz[:, 1]), xytext=(-1.25, 0.95),
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
axs[1].set_xlim(-2.75, 0.35); axs[1].set_ylim(-1.45, 1.45)
axs[1].set_title("(b) $x$-space, after $\\mathbf{g}$", fontsize=8.5, pad=2)
lm.save(fig, __file__, "ch04_jacobian")
