"""Chapter 1: (1) zooming in on a smooth curve until it is a straight line;
(2) three functions that zooming does NOT straighten (corner, jump, vertical)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch

lm.setup(accent="6C3483")


def f(x):
    return np.sin(1.3 * x) + 0.35 * np.sin(4.1 * x) + 0.1 * x


def fp(x):
    return 1.3 * np.cos(1.3 * x) + 0.35 * 4.1 * np.cos(4.1 * x) + 0.1


def fig_zoom():
    x0 = 0.9
    y0, m = f(x0), fp(x0)
    widths = [2.4, 0.6, 0.15, 0.0375]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.95))
    axes = []
    for i, w in enumerate(widths):
        ax = fig.add_axes([0.005 + i * 0.25, 0.04, 0.225, 0.74])
        xs = np.linspace(x0 - w, x0 + w, 600)
        ax.plot(xs, f(xs), color=lm.ACCENT, lw=1.8, zorder=3)
        ax.plot(xs, y0 + m * (xs - x0), color=lm.CORAL, lw=1.0, ls=(0, (3, 2)), zorder=4)
        ax.scatter([x0], [y0], s=14, color=lm.INK, zorder=5)
        ax.set_xlim(x0 - w, x0 + w); ax.set_ylim(y0 - 0.8 * w, y0 + 0.8 * w)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.7)
        if i < len(widths) - 1:
            wn = widths[i + 1]
            ax.add_patch(Rectangle((x0 - wn, y0 - 0.8 * wn), 2 * wn, 1.6 * wn, fill=False,
                                   ec=lm.GRAY, lw=0.8, zorder=6))
        label = ["(a) a wiggly curve", r"(b) zoom $\times 4$", r"(c) zoom $\times 16$",
                 r"(d) zoom $\times 64$"][i]
        fig.text(0.005 + i * 0.25, 0.97, label, fontsize=8.5, va="top")
        axes.append(ax)
    for i in range(len(widths) - 1):
        wn = widths[i + 1]
        for dy in (+1, -1):
            con = ConnectionPatch(xyA=(x0 + wn, y0 + dy * 0.8 * wn), coordsA=axes[i].transData,
                                  xyB=(x0 - wn * 1.0, y0 + dy * 0.8 * wn * 1.0),
                                  coordsB=axes[i + 1].transData,
                                  color=lm.GRAY, lw=0.5, alpha=0.6)
            fig.add_artist(con)
    axes[0].annotate(
        "tangent line", xy=(x0 - 1.4, y0 - m * 1.4), xytext=(x0 + 0.1, y0 + 1.4),
        color=lm.CORAL, fontsize=7.8,
        arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2, shrinkB=3,
                        connectionstyle="arc3,rad=0.15"))
    axes[3].text(x0 - 0.035, y0 - 0.022, "curve and line\nnow indistinguishable",
                 color=lm.INK, fontsize=7.5, va="top")
    lm.save(fig, __file__, "ch01_zoom")


def fig_kinks():
    relu = lambda x: np.maximum(x, 0)
    step = lambda x: (x >= 0).astype(float)
    cbrt = lambda x: np.cbrt(x)
    fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.1))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.04, hspace=0.42, wspace=0.18)
    titles = ["(a) ReLU: a corner", "(b) step: a jump", r"(c) $\sqrt[3]{x}$: a vertical tangent"]
    for j in range(3):
        for i, w in enumerate([1.5, 0.015]):
            ax = axs[i, j]
            xs = np.linspace(-w, w, 801)
            if j == 0:
                ax.plot(xs, relu(xs), color=lm.ACCENT, lw=1.8)
                ax.set_ylim(-0.6 * w, 1.0 * w)
            elif j == 1:
                ax.plot(xs[xs < 0], np.zeros((xs < 0).sum()), color=lm.ACCENT, lw=1.8)
                ax.plot(xs[xs >= 0], np.ones((xs >= 0).sum()), color=lm.ACCENT, lw=1.8)
                ax.scatter([0], [0], s=16, facecolor="white", edgecolor=lm.ACCENT, lw=1.2, zorder=5)
                ax.scatter([0], [1], s=16, color=lm.ACCENT, zorder=5)
                ax.set_ylim(-0.4, 1.4)
            else:
                ax.plot(xs, cbrt(xs), color=lm.ACCENT, lw=1.8)
                ax.set_ylim(-0.9 * w, 0.9 * w)   # equal zoom on both axes
            ax.set_xlim(-w, w)
            ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
            ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
            ax.set_xticks([-w, 0, w]); ax.set_xticklabels([f"{-w:g}", "0", f"{w:g}"], fontsize=7)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.tick_params(length=2)
        axs[0, j].set_title(titles[j], fontsize=8.5, loc="left", pad=4)
        axs[1, j].set_title([r"zoom $\times 100$: still a corner",
                             r"stretch $x$ $\times 100$: still a jump",
                             r"zoom $\times 100$: a vertical line"][j],
                            fontsize=7.8, loc="left", pad=3, color=lm.GRAY)
    lm.save(fig, __file__, "ch01_kinks")


fig_zoom()
fig_kinks()
