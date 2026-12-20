"""Chapter 1: the linear latent variable model of Example ch01-ppca
(Figure ch01_ppca).

z ~ N(0, 1), x = w z + eps, w = (2, 1), eps ~ N(0, 0.25 I).
(a) 400 samples (seeded), coloured by their latent z, the line w z, and the
    exact marginal density N(0, C), C = w w^T + 0.25 I, as contours; the two
    query points a = (2, 1) (on the line) and b = (-1, 2) (off it) with
    their exact log-densities.
(b) inference for a: the prior N(0, 1) and the exact posterior
    N(20/21, 1/21) over z.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lmstyle as lm

lm.setup(accent="C2185B")
ZMAP = LinearSegmentedColormap.from_list("z", [lm.BLUE, lm.PURPLE, lm.ACCENT])
w = np.array([2.0, 1.0]); s2 = 0.25
C = np.outer(w, w) + s2 * np.eye(2); Ci = np.linalg.inv(C)


def logN(X):
    q = np.einsum("...i,ij,...j->...", X, Ci, X)
    return -0.5 * q - 0.5 * np.log(np.linalg.det(C)) - np.log(2 * np.pi)


a = np.array([2.0, 1.0]); b = np.array([-1.0, 2.0])
la, lb = logN(a), logN(b)
prec = 1 + w @ w / s2; mpost = (w @ a / s2) / prec
print("log p(a), log p(b):", la, lb, "posterior mean, var:", mpost, 1 / prec)

rng = np.random.default_rng(1)
z = rng.standard_normal(400)
X = z[:, None] * w + np.sqrt(s2) * rng.standard_normal((400, 2))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                        gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.25))
ax = axs[0]
xs = np.linspace(-6, 6, 300); ys = np.linspace(-3.2, 3.2, 200)
G = np.stack(np.meshgrid(xs, ys), -1)
P = np.exp(logN(G))
ax.contour(xs, ys, P, levels=P.max() * np.exp(-0.5 * np.array([9, 4, 1])),
           colors=lm.GRAY, linewidths=0.6)
tt = np.linspace(-3, 3, 2)
ax.plot(tt * w[0], tt * w[1], color=lm.INK, lw=0.7, ls="--")
ax.scatter(X[:, 0], X[:, 1], c=z, cmap=ZMAP, vmin=-2.5, vmax=2.5, s=3, lw=0, alpha=0.8)
for pt, l, off, txt in [(a, la, (2.6, -1.9), "$\\mathbf{a}$: on the line"),
                        (b, lb, (-5.8, 0.35), "$\\mathbf{b}$: off the line")]:
    ax.plot(*pt, "o", ms=5, mfc="white", mec=lm.INK, mew=1.0, zorder=5)
    lm.annotate(ax, f"{txt}\n$\\log p = {l:.2f}$", tuple(pt), off, color=lm.INK)
lm.annotate(ax, "the line $\\mathbf{w}z$", (4.6, 2.3), (3.7, 0.15), color=lm.INK)
ax.set_xlim(-6, 6); ax.set_ylim(-3.2, 3.2); ax.set_aspect("equal")
ax.set_xlabel("$x_1$", labelpad=1); ax.set_ylabel("$x_2$", labelpad=1)
ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_yticks([-2, 0, 2])
ax.set_title("(a) samples and the marginal $p(\\mathbf{x})$", fontsize=8.5, loc="left", pad=3)

ax = axs[1]; ax.set_box_aspect((6.4 / 12) * 1.45)
zz = np.linspace(-3.2, 3.2, 600)
prior = np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi)
post = np.exp(-0.5 * prec * (zz - mpost) ** 2) * np.sqrt(prec / (2 * np.pi))
ax.fill_between(zz, prior, color=lm.GRAY, alpha=0.25, lw=0)
ax.plot(zz, prior, color=lm.GRAY, lw=1.2)
ax.fill_between(zz, post, color=lm.ACCENT, alpha=0.2, lw=0)
ax.plot(zz, post, color=lm.ACCENT, lw=1.4)
ax.axvline(1.0, color=lm.INK, lw=0.6, ls=":")
ax.text(-3.0, 0.5, "prior $p(z)$", fontsize=7.5, color="#666666")
lm.annotate(ax, f"posterior $p(z \\mid \\mathbf{{a}})$\nmean {mpost:.3f}, sd {np.sqrt(1/prec):.2f}",
            (mpost + 0.25, 1.2), (-3.0, 1.45), color=lm.ACCENT)
ax.text(1.08, 1.88, "$z = 1$", fontsize=7.5, color=lm.INK)
ax.set_xlim(-3.2, 3.2); ax.set_ylim(0, 2.0)
ax.set_xlabel("latent $z$", labelpad=1); ax.set_yticks([0, 1, 2])
ax.set_ylabel("density", labelpad=1)
ax.set_title("(b) inference: which $z$ made $\\mathbf{a}$?", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch01_ppca")
