"""Chapter 4: probability -> odds -> log-odds.
Top axis: probability p in (0, 1). Bottom axis: log-odds a = log(p / (1 - p)).
Each connector joins p to its log-odds and is labelled with the odds p:(1-p).
Figure: ch04_logodds."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def fig_logodds():
    fig, ax = lm.figure("text", aspect=0.36)
    # map: probability axis on top drawn over x in [-4.6, 4.6] linearly in p
    L = 4.6
    def px(p):            # probability -> horizontal position on top line
        return -L + 2 * L * p
    yt, yb = 1.0, 0.0
    ax.plot([px(0), px(1)], [yt, yt], color=lm.INK, lw=1.0)
    ax.plot([-L, L], [yb, yb], color=lm.INK, lw=1.0)
    ax.annotate("", xy=(L + 0.35, yb), xytext=(L, yb),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
    ax.annotate("", xy=(-L - 0.35, yb), xytext=(-L, yb),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
    ps = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    def odds(p):
        n, d = p, 1 - p
        return f"{n/d:.3g}:1" if p >= 0.5 else f"1:{d/n:.3g}"
    for p in ps:
        a = np.log(p / (1 - p))
        col = lm.GRAY if p == 0.5 else (lm.BLUE if p < 0.5 else lm.CORAL)
        ax.plot([px(p), a], [yt, yb], color=col, lw=1.1, alpha=0.85)
        ax.scatter([px(p)], [yt], s=11, color=col, zorder=4)
        ax.scatter([a], [yb], s=11, color=col, zorder=4)
        ax.text(px(p), yt + 0.09, f"{p:g}", ha="center", fontsize=7, color="#444444")
        ax.text(a, yb - 0.11, f"{a:.2f}".replace("-", "$-$") if p != 0.5 else "0",
                ha="center", va="top", fontsize=7, color="#444444")
        xm = 0.5 * (px(p) + a)
        ax.text(xm, 0.5, odds(p), fontsize=6.5, color=col if p != 0.5 else lm.INK, ha="center",
                va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=5)
    for p in (0, 1):
        ax.plot([px(p)] * 2, [yt - 0.05, yt + 0.05], color=lm.INK, lw=1.0)
        ax.text(px(p), yt + 0.09, f"{p}", ha="center", fontsize=7, color="#444444")
    ax.text(-L - 0.1, yt + 0.33, "probability $p$", fontsize=8.5, ha="left", color=lm.INK)
    ax.text(-L - 0.1, 0.5, "odds", fontsize=8, ha="left", va="center", color="#555555")
    ax.text(-L - 0.1, yb - 0.4, "log-odds $a = \\log\\dfrac{p}{1-p}$", fontsize=8.5, ha="left",
            va="top", color=lm.INK)
    ax.text(L + 0.4, yb - 0.4, "runs from $-\\infty$ to $+\\infty$", fontsize=7.5, ha="right", va="top", color="#666666")
    ax.text(L + 0.4, yt + 0.33, "squeezed between 0 and 1", fontsize=7.5, ha="right", color="#666666")
    ax.set_xlim(-L - 0.5, L + 0.5); ax.set_ylim(-0.8, 1.5)
    ax.axis("off")
    lm.save(fig, __file__, "ch04_logodds")


if __name__ == "__main__":
    fig_logodds()
