"""Chapter 6, figure ch06_score: what a score function looks like.

(a) a 1D two-bump density, (b) its score d/dx log p, (c) a 2D three-bump
density (filled contours) with its score field (arrows).  All exact.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ch06_common import np, Mixture, clean_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="C2185B")

M1 = Mixture([0.4, 0.6], [[-1.6], [1.3]], [0.45 ** 2, 0.7 ** 2])
xs = np.linspace(-3.6, 3.8, 600)[:, None]
p = np.exp(M1.logpdf(xs))
s = M1.score(xs)[:, 0]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))
gs = GridSpec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1.15],
              wspace=0.12, hspace=0.18, figure=fig)
axp = fig.add_subplot(gs[0, 0])
axs = fig.add_subplot(gs[1, 0], sharex=axp)
ax2 = fig.add_subplot(gs[:, 1])

# (a) density
axp.fill_between(xs[:, 0], p, color=lm.ACCENT, alpha=0.13, lw=0)
axp.plot(xs[:, 0], p, color=lm.ACCENT)
axp.set_ylabel(r"$p(x)$")
axp.set_yticks([])
axp.set_ylim(0, p.max() * 1.25)
axp.tick_params(labelbottom=False)
axp.text(0.01, 0.98, "(a) a density", transform=axp.transAxes, va="top", fontsize=8.5)

# (b) score with arrows along the axis
axs.axhline(0, color="#999999", lw=0.6)
axs.plot(xs[:, 0], s, color=lm.CORAL)
axs.set_ylabel(r"$\frac{d}{dx}\log p(x)$")
axs.set_ylim(-5.5, 5.5)
axs.set_xlabel("$x$")
axs.text(0.01, 0.03, "(b) its score", transform=axs.transAxes, va="bottom", ha="left", fontsize=8.5)
# zeros of the score: two peaks and one valley
zc = np.where(np.diff(np.sign(s)) != 0)[0]
for i in zc:
    x0 = xs[i, 0]
    for ax in (axp, axs):
        ax.axvline(x0, color="#bbbbbb", lw=0.6, ls=(0, (2, 2)), zorder=0)
# little arrows on the score axis showing which way the score pushes
for xa in [-3.2, -2.5, -0.9, 0.0, 0.55, 2.5, 3.3]:
    sv = M1.score(np.array([[xa]]))[0, 0]
    L = 0.35 * np.sign(sv)
    axp.annotate("", xy=(xa + L, 0.035), xytext=(xa, 0.035),
                 arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=1.0))
lm.annotate(axs, "peak: zero score", (xs[zc[0], 0], 0), (-3.5, -2.9), color="#555555")
lm.annotate(axs, "valley: zero score,\nbut it pushes away", (xs[zc[1], 0], 0), (0.45, 2.9),
            color="#555555")

# (c) 2D field
M2 = Mixture([0.5, 0.3, 0.2], [[-1.1, -0.6], [1.2, -0.4], [0.1, 1.25]],
             [0.32 ** 2, 0.4 ** 2, 0.3 ** 2])
g = np.linspace(-2.4, 2.4, 300)
GX, GY = np.meshgrid(g, g)
P = np.exp(M2.logpdf(np.stack([GX.ravel(), GY.ravel()], 1))).reshape(GX.shape)
ax2.contourf(GX, GY, P, levels=np.linspace(0.02, P.max(), 12), cmap=lm.cmap(), alpha=0.9, extend="neither")
ax2.contour(GX, GY, P, levels=6, colors=[lm.ACCENT], linewidths=0.4, alpha=0.5)
q = np.linspace(-2.2, 2.2, 15)
QX, QY = np.meshgrid(q, q)
Q = np.stack([QX.ravel(), QY.ravel()], 1)
S = M2.score(Q)
n = np.linalg.norm(S, axis=1, keepdims=True)
Sc = S / n * np.minimum(n, 6.0) / 6.0           # cap lengths for legibility
ax2.quiver(Q[:, 0], Q[:, 1], Sc[:, 0], Sc[:, 1], color=lm.CORAL, angles="xy",
           scale_units="xy", scale=3.2, width=0.006, headwidth=3.5, headlength=4)
clean_axes(ax2, 2.4)
ax2.set_title(r"(c) $\nabla_{\mathbf{x}}\log p(\mathbf{x})$ in two dimensions", fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch06_score")
