"""Chapter 4: convex functions (chords and tangents), and a tiny network that isn't convex."""
import numpy as np
import matplotlib.pyplot as plt
from ch04_common import lm, TERRAIN, arrow, frame


def fig_convex_function():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25))
    f = lambda x: 0.32*x**2 + 0.5*np.exp(0.45*x) - 0.2*x
    fp = lambda x: 0.64*x + 0.225*np.exp(0.45*x) - 0.2
    x = np.linspace(-3, 3, 300)
    # (a) chord above
    ax = axs[0]
    ax.plot(x, f(x), color=lm.ACCENT, lw=2.2)
    a, b, th = -2.3, 2.2, 0.62
    z = th*a + (1 - th)*b
    ax.plot([a, b], [f(a), f(b)], color=lm.CORAL, lw=1.3)
    ax.plot([a, b], [f(a), f(b)], "o", ms=3.5, color=lm.CORAL)
    ch = th*f(a) + (1 - th)*f(b)
    ax.plot([z, z], [f(z), ch], color=lm.INK, lw=0.8, ls=(0, (2, 1.5)))
    ax.plot([z], [f(z)], "o", ms=3.5, color=lm.ACCENT); ax.plot([z], [ch], "o", ms=3.5, color=lm.CORAL)
    ax.text(a, f(a) + 0.25, r"$\mathbf{x}$", ha="center", fontsize=8.5)
    ax.text(b, f(b) + 0.25, r"$\mathbf{y}$", ha="center", fontsize=8.5)
    lm.annotate(ax, "chord value\n$\\theta f(\\mathbf{x})+(1-\\theta)f(\\mathbf{y})$", xy=(z, ch),
                xytext=(-2.75, 4.3), color=lm.CORAL)
    lm.annotate(ax, "$f(\\theta\\mathbf{x}+(1-\\theta)\\mathbf{y})$", xy=(z, f(z)),
                xytext=(0.0, -0.75), color=lm.ACCENT)
    ax.set_title("(a) every chord lies above", loc="left", fontsize=8.5)
    # (b) tangents below
    ax = axs[1]
    ax.plot(x, f(x), color=lm.ACCENT, lw=2.2, zorder=5)
    for x0 in [-2.3, -1.2, -0.1, 1.0, 2.1]:
        xx = np.linspace(x0 - 0.85, x0 + 0.85, 2)
        ax.plot(xx, f(x0) + fp(x0)*(xx - x0), color=lm.GREEN, lw=1.1)
        ax.plot([x0], [f(x0)], "o", ms=3, color=lm.GREEN, zorder=6)
    ax.text(0.0, 4.6, "every tangent\nlies below", color=lm.GREEN, fontsize=8, ha="center", va="top")
    ax.set_title("(b) every tangent lies below", loc="left", fontsize=8.5)
    # (c) non-convex
    ax = axs[2]
    g = lambda x: 0.12*x**4 - 0.75*x**2 + 0.35*x + 1.6
    ax.plot(x, g(x), color=lm.ACCENT, lw=2.2)
    a, b = -2.4, 0.45
    ax.plot([a, b], [g(a), g(b)], color=lm.CORAL, lw=1.3)
    ax.plot([a, b], [g(a), g(b)], "o", ms=3.5, color=lm.CORAL)
    xs = np.linspace(-3, 3, 4001); gs = g(xs)
    i_loc = np.argmin(np.where(xs > 0, gs, 9)); i_glob = np.argmin(gs)
    ax.plot([xs[i_loc]], [gs[i_loc]], "o", ms=4, color=lm.GOLD, mec=lm.WARN, zorder=6)
    ax.plot([xs[i_glob]], [gs[i_glob]], "o", ms=4, color=lm.GREEN, zorder=6)
    lm.annotate(ax, "chord dips\nbelow graph", xy=(-0.35, g(a) + (g(b) - g(a))*(-0.35 - a)/(b - a)),
                xytext=(-2.85, 4.15), color=lm.CORAL)
    lm.annotate(ax, "local min:\na trap", xy=(xs[i_loc], gs[i_loc]), xytext=(0.75, 3.0), color=lm.WARN)
    lm.annotate(ax, "global min", xy=(xs[i_glob], gs[i_glob]), xytext=(-1.0, -0.85), color=lm.GREEN)
    ax.set_title("(c) not convex", loc="left", fontsize=8.5)
    for ax in axs:
        ax.set_xlim(-3, 3); ax.set_ylim(-1.0, 4.8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(w_pad=1.2)
    lm.save(fig, __file__, "ch04_convex_function")


def fig_nonconvex_net():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7),
                            gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]
    s = np.linspace(-2, 2, 401); W1, W2 = np.meshgrid(s, s)
    L = (W1*W2 - 1)**2
    lv = [0.05, 0.25, 0.6, 1.0, 1.6, 2.5, 4, 6]
    ax.contourf(W1, W2, L, levels=np.concatenate([[0], lv, [100]]), cmap=TERRAIN.reversed(), alpha=0.28)
    ax.contour(W1, W2, L, levels=lv, colors=lm.ACCENT, linewidths=0.5)
    for sgn in (1, -1):
        t = np.linspace(0.5, 2, 100)*sgn
        ax.plot(t, 1/t, color=lm.GREEN, lw=2.0)
    ax.plot([-1, 1], [-1, 1], color=lm.CORAL, lw=1.3, ls=(0, (3, 2)))
    ax.plot([1, -1], [1, -1], "o", ms=4.5, color=lm.GREEN, mec="white", mew=0.7, zorder=6)
    ax.plot([0], [0], "X", ms=6, color=lm.CORAL, mec="white", mew=0.6, zorder=6)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=0.8)
    ax.text(1.05, 1.15, "$(1,1)$", fontsize=8, color=lm.GREEN, bbox=bb)
    ax.text(-1.0, -1.32, "$(-1,-1)$", fontsize=8, color=lm.GREEN, ha="center", va="top", bbox=bb)
    ax.text(0.12, -0.32, "saddle", fontsize=8, color=lm.CORAL, bbox=bb)
    ax.annotate("$w_1w_2=1$:\nperfect fit", xy=(1.6, 1/1.6), xytext=(0.55, -1.75), fontsize=7.5,
                color=lm.GREEN, bbox=bb, arrowprops=dict(arrowstyle="-|>", color=lm.GREEN, lw=0.8,
                connectionstyle="arc3,rad=0.2"))
    ax.set_aspect("equal"); ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$w_1$", labelpad=1); ax.set_ylabel("$w_2$", labelpad=0)
    ax.set_title(r"(a) $\mathcal{L}(w_1,w_2)=(w_1w_2-1)^2$", loc="left", fontsize=8.5)
    ax = axs[1]
    t = np.linspace(0, 1, 300)
    wv = 2*t - 1
    ax.plot(t, (wv**2 - 1)**2, color=lm.ACCENT, lw=2.2)
    ax.plot([0, 1], [0, 0], color=lm.CORAL, lw=1.3, ls=(0, (3, 2)))
    ax.plot([0, 1], [0, 0], "o", ms=4.5, color=lm.GREEN, mec="white", mew=0.7, zorder=6, clip_on=False)
    ax.plot([0.5], [1], "X", ms=6, color=lm.CORAL, mec="white", mew=0.6, zorder=6)
    lm.annotate(ax, "halfway: loss 1,\nworse than either end", xy=(0.5, 1.0), xytext=(0.6, 1.15),
                color=lm.CORAL)
    ax.text(0.5, 0.06, "the chord (loss 0 at both ends)", color=lm.CORAL, fontsize=7.5, ha="center")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.04, 1.35)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["$(-1,-1)$", "$(0,0)$", "$(1,1)$"])
    ax.set_ylabel("loss", labelpad=1)
    ax.set_xlabel("position along the straight segment", labelpad=1)
    ax.set_title("(b) the loss along the dashed segment", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch04_nonconvex_net")


if __name__ == "__main__":
    fig_convex_function()
    fig_nonconvex_net()
