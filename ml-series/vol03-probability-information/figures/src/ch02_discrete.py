"""Chapter 2: discrete distributions and their summaries.
Figures: ch02_dice (PMF + CDF of the sum of two dice), ch02_balance (the mean
as a balance point, geometric 'rolls until a six'), ch02_spread (same mean,
different spread: S = D1 + D2 versus 2*D1), ch02_losses (squared vs absolute
loss: minimised by the mean and the median)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_dice():
    s = np.arange(2, 13)
    p = (6 - np.abs(s - 7)) / 36
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35))
    ax = axes[0]
    ax.bar(s, p, width=0.72, color=A, alpha=0.9, zorder=3)
    for k, pk in zip(s, p):
        ax.text(k, pk + 0.004, f"{int(round(pk*36))}", ha="center", va="bottom",
                fontsize=7, color="#555555")
    ax.set_xticks(s)
    ax.set_yticks([0, 2/36, 4/36, 6/36])
    ax.set_yticklabels(["0", r"$\frac{2}{36}$", r"$\frac{4}{36}$", r"$\frac{6}{36}$"])
    ax.set_xlabel("sum $s$")
    ax.set_ylabel(r"$p(s)=P(S=s)$")
    ax.set_ylim(0, 0.2)
    ax.text(12.6, 0.19, r"bar labels: ways out of 36", fontsize=7, color="#555555", ha="right", va="top")
    ax.set_title("(a) probability mass function", loc="left", fontsize=8.5)

    ax = axes[1]
    F = np.cumsum(p)
    xs = np.concatenate([[0.8], s, [13.2]])
    Fs = np.concatenate([[0], F, [1]])
    for i in range(len(xs) - 1):
        ax.plot([xs[i], xs[i + 1]], [Fs[i], Fs[i]], color=A, lw=1.8, zorder=3)
    for k, Fk, Fprev in zip(s, F, np.concatenate([[0], F[:-1]])):
        ax.plot([k, k], [Fprev, Fk], color=A, lw=0.6, ls=(0, (2, 2)), alpha=0.6)
        ax.scatter([k], [Fk], s=14, color=A, zorder=4)
        ax.scatter([k], [Fprev], s=14, facecolor="white", edgecolor=A, zorder=4, lw=0.9)
    ax.set_xticks(s)
    ax.set_xlim(0.8, 13.2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("$s$")
    ax.set_ylabel(r"$F(s)=P(S\leq s)$")
    # highlight F(4) = 6/36
    lm.annotate(ax, r"$F(4)=\frac{6}{36}$: jump sizes" "\n" r"$\frac{1}{36}+\frac{2}{36}+\frac{3}{36}$",
                xy=(4.15, 6/36), xytext=(7.6, 0.08), color=lm.CORAL)
    lm.annotate(ax, "jump at 7\nhas height $\\frac{6}{36}$", xy=(7, 0.5), xytext=(8.3, 0.36), color=lm.CORAL)
    ax.set_title("(b) cumulative distribution function", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch02_dice")


def geometric(kmax=30):
    k = np.arange(1, kmax + 1)
    return k, (5 / 6) ** (k - 1) / 6


def fig_balance():
    k, p = geometric(26)
    fig, ax = lm.figure("text", aspect=0.5)
    ax.bar(k, p, width=0.7, color=A, alpha=0.88, zorder=3)
    # beam and fulcrum
    ax.plot([0.3, 26.7], [0, 0], color="#555555", lw=1.6, zorder=4, solid_capstyle="butt")
    tri = Polygon([[6, 0], [6 - 0.75, -0.022], [6 + 0.75, -0.022]], closed=True,
                  color=lm.CORAL, zorder=5)
    ax.add_patch(tri)
    ax.text(6, -0.027, r"mean $\mathbb{E}[K]=6$", ha="center", va="top", fontsize=8.5, color=lm.CORAL)
    ax.plot([4, 4], [0.0, 0.158], color=lm.BLUE, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(4.25, 0.165, "median 4: half the mass is at or left of here", fontsize=7.5,
            color=lm.BLUE, va="center", ha="left")
    lm.annotate(ax, "a long right tail:\nfew but far-out values\npull the balance point right",
                xy=(18, 0.008), xytext=(14.5, 0.085), color="#555555")
    for t in [1, 5, 10, 15, 20, 25]:
        ax.text(t, -0.005, str(t), ha="center", va="top", fontsize=8, color="#555555")
    ax.set_xlim(0.2, 26.8)
    ax.set_ylim(-0.06, 0.18)
    ax.set_xticks([])
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    ax.spines["left"].set_bounds(0, 0.15)
    ax.spines["bottom"].set_visible(False)
    ax.text(26.5, -0.027, "$k$ = rolls until the first six", ha="right", va="top", fontsize=8)
    ax.set_ylabel("$p(k)$")
    lm.save(fig, __file__, "ch02_balance")


def fig_spread():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), sharey=True)
    # (a) S = D1 + D2
    s = np.arange(2, 13); p = (6 - np.abs(s - 7)) / 36
    sd = np.sqrt(35 / 6)
    # (b) 2*D1
    t = np.arange(2, 13, 2); q = np.full(6, 1 / 6)
    sd2 = np.sqrt(35 / 3)
    for ax, xs, ps, sdv, title, col in [
            (axes[0], s, p, sd, r"(a) $S = D_1 + D_2$: two independent rolls", A),
            (axes[1], t, q, sd2, r"(b) $T = 2D_1$: one roll, doubled", lm.PURPLE)]:
        ax.bar(xs, ps, width=0.72, color=col, alpha=0.88, zorder=3)
        ax.plot([7, 7], [0, 0.222], color=lm.CORAL, lw=1.1, zorder=2)
        ax.text(7, 0.226, "mean 7", color=lm.CORAL, fontsize=8, ha="center", va="bottom")
        y0 = 0.19
        ax.annotate("", xy=(7 - sdv, y0), xytext=(7 + sdv, y0),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(7 + sdv / 2, y0 + 0.004, rf"$\sigma\approx{sdv:.2f}$", fontsize=8,
                va="bottom", ha="center")
        ax.set_xticks(range(2, 13))
        ax.set_xlim(1.2, 13.8 if col == A else 13.8)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("value")
    axes[0].set_ylabel("probability")
    axes[0].set_ylim(0, 0.25)
    axes[0].set_yticks([0, 0.05, 0.1, 0.15])
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch02_spread")


INK = lm.INK


def fig_losses():
    k, p = geometric(400)
    c = np.linspace(0, 14, 561)
    sq = np.array([(p * (k - ci) ** 2).sum() for ci in c])
    ab = np.array([(p * np.abs(k - ci)).sum() for ci in c])
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.3))
    ax = axes[0]
    ax.plot(c, sq, color=A)
    ax.scatter([6], [30], color=lm.CORAL, zorder=5, s=22)
    ax.axhline(30, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
    lm.annotate(ax, "minimum at the mean, $c=6$;\nheight $=\\mathrm{Var}(K)=30$", xy=(6, 30.5),
                xytext=(6.8, 105), color=lm.CORAL)
    ax.set_xlabel("guess $c$")
    ax.set_ylabel(r"$\mathbb{E}[(K-c)^2]$")
    ax.set_ylim(0, 140)
    ax.set_title("(a) expected squared error", loc="left", fontsize=8.5)
    ax = axes[1]
    ax.plot(c, ab, color=lm.BLUE)
    i = np.argmin(ab)
    ax.scatter([c[i]], [ab[i]], color=lm.BLUE, zorder=5, s=22)
    ax.axvline(6, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
    ax.text(6.15, 10.3, "mean", color=lm.CORAL, fontsize=7.5)
    lm.annotate(ax, "minimum at the\nmedian, $c=4$", xy=(c[i], ab[i] + 0.1), xytext=(5.9, 6.7), color=lm.BLUE)
    ax.set_xlabel("guess $c$")
    ax.set_ylabel(r"$\mathbb{E}\,|K-c|$")
    ax.set_ylim(3, 11)
    ax.set_title("(b) expected absolute error", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    print("abs min at", c[i], ab[i])
    lm.save(fig, __file__, "ch02_losses")


if __name__ == "__main__":
    fig_dice(); fig_balance(); fig_spread(); fig_losses()
