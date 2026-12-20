"""Chapter 4: Jensen's inequality as a centre-of-mass picture (convex x^2, concave ln x)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from ch04_common import lm


def panel(ax, f, xs, w, xlim, ylim, convex):
    x = np.linspace(*xlim, 400)
    ax.plot(x, f(x), color=lm.ACCENT, lw=2.2, zorder=3)
    P = np.c_[xs, f(xs)]
    ax.add_patch(Polygon(P, closed=True, fc=lm.GOLD, alpha=0.18, ec=lm.GOLD, lw=0.8, zorder=1))
    for (px, py), wi in zip(P, w):
        ax.plot([px], [py], "o", ms=4 + 10*wi, color=lm.BLUE, alpha=0.85, mec="white", mew=0.6, zorder=5)
    xbar = np.dot(w, xs); fbar = np.dot(w, f(xs))
    ax.plot([xbar, xbar], [min(ylim[0], 0), max(fbar, f(xbar))], color=lm.GRAY, lw=0.6,
            ls=(0, (2, 2)), zorder=0)
    ax.plot([xbar], [fbar], "*", ms=10, color=lm.CORAL, mec="white", mew=0.5, zorder=6)
    ax.plot([xbar], [f(xbar)], "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.6, zorder=6)
    return xbar, fbar


def main():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6))
    # (a) convex: x^2 at 1, 2, 6 with equal weights
    ax = axs[0]
    xs = np.array([1.0, 2.0, 6.0]); w = np.ones(3)/3
    xbar, fbar = panel(ax, lambda x: x**2, xs, w, (0, 7), (-1, 40), True)
    lm.annotate(ax, "average of the values\n$\\frac{1}{3}(1+4+36)=13.67$", xy=(xbar, fbar),
                xytext=(0.2, 27), color=lm.CORAL)
    lm.annotate(ax, "value at the average\n$3^2=9$", xy=(xbar, 9), xytext=(3.9, 3.0), color=lm.ACCENT)
    ax.annotate("", xy=(xbar - 0.12, 9.4), xytext=(xbar - 0.12, fbar - 0.4),
                arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.7))
    ax.text(xbar - 0.25, (9 + fbar)/2, "gap $=4.67$\n(the variance)", fontsize=7.5, ha="right", va="center")
    ax.set_xlim(0, 7); ax.set_ylim(-1, 40)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title(r"(a) convex $f(x)=x^2$: average of $f$ $\geq$ $f$ of average", loc="left", fontsize=8.5)
    # (b) concave: ln x at 1, 4, 16
    ax = axs[1]
    xs = np.array([1.0, 4.0, 16.0]); w = np.ones(3)/3
    xbar, fbar = panel(ax, np.log, xs, w, (0.3, 18), (-1.3, 3.3), False)
    lm.annotate(ax, "$\\ln 7=1.95$", xy=(xbar, np.log(xbar)), xytext=(3.0, 2.85), color=lm.ACCENT)
    lm.annotate(ax, "average of the logs\n$\\ln 4=1.39$", xy=(xbar, fbar), xytext=(9.0, 0.05), color=lm.CORAL)
    ax.text(17.6, -1.05, "so arithmetic mean $7$\n$\\geq$ geometric mean $4$",
            fontsize=7.5, color=lm.INK, ha="right", va="bottom")
    ax.set_xlim(0, 18); ax.set_ylim(-1.3, 3.3)
    ax.set_xlabel("$x$", labelpad=1)
    ax.set_title(r"(b) concave $\ln x$: the inequality flips", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch04_jensen")


if __name__ == "__main__":
    main()
