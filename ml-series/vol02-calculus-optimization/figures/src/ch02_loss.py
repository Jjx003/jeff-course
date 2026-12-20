"""Chapter 2: a tiny regression problem and its loss landscape over (w, b)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from ch02_common import lm, TERRAIN, arrow

x = np.array([0, 1, 2, 3.0])
y = np.array([1, 3, 4, 6.0])


def loss(w, b):
    return np.mean((w[..., None] * x + b[..., None] - y) ** 2, axis=-1)


def grad(w, b):
    r = w * x + b - y
    return np.array([2 * np.mean(r * x), 2 * np.mean(r)])


fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.65))
cands = [((0.0, 0.0), "A", lm.CORAL), ((0.5, 2.0), "B", lm.GOLD),
         ((2.0, 0.0), "C", lm.BLUE), ((1.6, 1.1), "best", lm.GREEN)]
# (a) data and lines
ax = fig.add_axes([0.06, 0.15, 0.36, 0.72])
xx = np.linspace(-0.3, 3.3, 10)
labs = [f"{loss(np.array(w), np.array(b)):.4g}" for (w, b), _, _ in cands]  # computed, not typed
for i, ((w, b), name, c) in enumerate(cands):
    ax.plot(xx, w * xx + b, color=c, lw=1.5, zorder=2)
    sign = "+" if b >= 0 else "-"
    ax.text(-0.15, 6.9 - 0.62 * i, f"{name}: $\\mathcal{{L}}={labs[i]}$", color=c, fontsize=7.5, va="top")
ax.scatter(x, y, s=26, color=lm.INK, zorder=4)
ax.set_xlim(-0.3, 3.3); ax.set_ylim(-0.8, 7.2)
ax.set_xlabel("input $x$"); ax.set_ylabel("target $y$", labelpad=1)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 2, 4, 6])
fig.text(0.0, 0.97, "(a) four data points, four candidate lines $\\hat y = wx+b$", fontsize=8.5, va="top")
# (b) loss landscape
ax = fig.add_axes([0.62, 0.15, 0.36, 0.72])
ws = np.linspace(-0.6, 3.0, 300); bs = np.linspace(-1.5, 3.5, 300)
W, B = np.meshgrid(ws, bs)
Z = loss(W, B)
levels = np.geomspace(0.08, 40, 13)
ax.contourf(W, B, Z, levels=np.concatenate([[0.03], levels, [200]]), cmap=TERRAIN.reversed(),
            norm=LogNorm(0.02, 300), alpha=0.6)
ax.contour(W, B, Z, levels=levels, colors=lm.ACCENT, linewidths=0.5, alpha=0.8)
for (w, b), name, c in cands:
    mk = "*" if name == "best" else "o"
    ax.plot([w], [b], marker=mk, ms=9 if mk == "*" else 5.5, color=c, mec="white", mew=0.6, zorder=6)
    if name != "best":
        ax.text(w - 0.08, b + 0.17, name, ha='right', color=c, fontsize=8.5, fontweight="bold", zorder=6)
lm.annotate(ax, "minimum\n$(1.6,\\,1.1)$", xy=(1.62, 1.15), xytext=(2.05, 2.7), color=lm.GREEN,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
ax.set_xlabel("slope $w$"); ax.set_ylabel("intercept $b$", labelpad=1)
ax.set_xlim(ws[0], ws[-1]); ax.set_ylim(bs[0], bs[-1])
fig.text(0.56, 0.97, "(b) the loss $\\mathcal{L}(w,b)$ as a contour map", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch02_loss_landscape")
