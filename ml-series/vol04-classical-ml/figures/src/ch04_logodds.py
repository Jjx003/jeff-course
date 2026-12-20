"""Chapter 4: probability -> odds -> log-odds.
Top axis: probability p in (0, 1), drawn to scale. Bottom axis: log-odds
a = log(p / (1 - p)), drawn to scale. The seven points have odds
1:27, 1:9, 1:3, 1:1, 3:1, 9:1, 27:1, so each step multiplies the odds by 3:
on the log-odds axis the steps are all equal (log 3 = 1.10), while on the
probability axis they shrink towards the ends.
Figure: ch04_logodds."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def fig_logodds():
    fig, ax = lm.figure("text", aspect=0.40)
    L = 4.4                       # half-width of both axes, in log-odds units
    def px(p):                    # probability -> horizontal position on top line
        return -L + 2 * L * p
    yt, yb = 1.0, 0.0
    ax.plot([px(0), px(1)], [yt, yt], color=lm.INK, lw=1.0)
    ax.plot([-L, L], [yb, yb], color=lm.INK, lw=1.0)
    for s in (1, -1):
        ax.annotate("", xy=(s * (L + 0.35), yb), xytext=(s * L, yb),
                    arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
    for p in (0, 1):
        ax.plot([px(p)] * 2, [yt - 0.05, yt + 0.05], color=lm.INK, lw=1.0)
        ax.text(px(p), yt - 0.10, f"{p}", ha="center", va="top", fontsize=7.5, color="#444444")
    ks = [-3, -2, -1, 0, 1, 2, 3]          # odds 3^k : 1
    for k in ks:
        odds = 3.0 ** k
        p = odds / (1 + odds)
        a = np.log(odds)
        col = lm.GRAY if k == 0 else (lm.BLUE if k < 0 else lm.CORAL)
        ax.plot([px(p), a], [yt, yb], color=col, lw=1.2, alpha=0.9)
        ax.scatter([px(p)], [yt], s=13, color=col, zorder=4)
        ax.scatter([a], [yb], s=13, color=col, zorder=4)
        lab = f"{p:.3f}".rstrip("0").rstrip(".") if k not in (0,) else "0.5"
        dy = 0.10 if abs(k) != 3 else 0.10
        ax.text(px(p), yt + dy, lab, ha="center", fontsize=7.5, color="#444444")
        ax.text(a, yb - 0.10, "0" if k == 0 else f"{a:.2f}".replace("-", "$-$"),
                ha="center", va="top", fontsize=7.5, color="#444444")
        olab = "1:1" if k == 0 else (f"{int(odds)}:1" if k > 0 else f"1:{int(round(1/odds))}")
        t = 0.47
        ax.text((1 - t) * px(p) + t * a, yt - t, olab, fontsize=7, color=col if k else lm.INK,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=5)
    # equal steps on the log-odds axis
    for k in range(0, 3):
        a0, a1 = np.log(3.0 ** k), np.log(3.0 ** (k + 1))
        ax.annotate("", xy=(a1 - 0.04, yb - 0.42), xytext=(a0 + 0.04, yb - 0.42),
                    arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8))
        ax.text(0.5 * (a0 + a1), yb - 0.50, "$\\times 3$", ha="center", va="top", fontsize=7,
                color=lm.CORAL)
    ax.text(-L - 0.45, yt + 0.42, "probability $p$", fontsize=8.5, ha="left", color=lm.INK)
    ax.text(L + 0.45, yt + 0.42, "steps shrink near 0 and 1", fontsize=7.5, ha="right",
            color="#666666")
    ax.text(-L - 0.45, yt - 0.47, "odds", fontsize=8, ha="left", va="center", color="#555555")
    ax.text(-L - 0.45, yb - 0.42, "log-odds\n$a = \\log\\frac{p}{1-p}$", fontsize=8.5,
            ha="left", va="top", color=lm.INK, linespacing=1.3)
    ax.text(L + 0.45, yb - 0.80, "each tripling of the odds\nis the same step, $\\log 3 \\approx 1.10$",
            fontsize=7.5, ha="right", va="top", color="#666666", linespacing=1.25)
    ax.set_xlim(-L - 0.5, L + 0.5); ax.set_ylim(-1.35, 1.6)
    ax.axis("off")
    lm.save(fig, __file__, "ch04_logodds")


if __name__ == "__main__":
    fig_logodds()
