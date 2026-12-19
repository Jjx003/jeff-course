"""Chapter 8: turning uniform numbers into samples (inverse-CDF method).
Figure:
  ch08_inverse_cdf  (a) exponential(1): ten evenly spaced u values pushed
                    through F^{-1}(u) = -ln(1-u), plus a histogram of 20,000
                    samples against the density; (b) the categorical
                    (mat 0.5, sofa 0.3, roof 0.2): staircase CDF, u = 0.83
                    lands on 'roof', and frequencies from 20,000 draws.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_inverse():
    rng = np.random.default_rng(2)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1], width_ratios=[1.35, 1],
                          hspace=0.3, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0]); axh = fig.add_subplot(gs[1, 0], sharex=ax)
    x = np.linspace(0, 4, 400)
    ax.plot(x, 1 - np.exp(-x), color=A, lw=1.9)
    us = np.arange(0.05, 1.0, 0.1)
    for u in us:
        xu = -np.log(1 - u)
        ax.plot([0, xu], [u, u], color=lm.CORAL, lw=0.7, alpha=0.9)
        ax.plot([xu, xu], [u, 0], color=lm.CORAL, lw=0.7, alpha=0.9, ls=(0, (2, 1.5)))
        ax.plot([0], [u], "o", color=lm.CORAL, ms=3, clip_on=False, zorder=5)
        ax.plot([xu], [0], "v", color=lm.CORAL, ms=3.2, clip_on=False, zorder=5)
    ax.set_xlim(0, 4); ax.set_ylim(0, 1.02)
    ax.set_ylabel("$u = F(x)$")
    ax.set_yticks([0, 0.5, 1])
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_title(r"(a) exponential: $x = F^{-1}(u) = -\ln(1-u)$", loc="left", fontsize=8.5)
    ax.text(2.2, 0.55, "evenly spaced $u$'s\nbunch up where\n$F$ is steep",
            fontsize=7.8, color=lm.INK)
    s = -np.log(1 - rng.random(20000))
    axh.hist(s, bins=np.arange(0, 4.01, 0.125), density=True, color=lm.GRAY, alpha=0.45, lw=0)
    axh.plot(x, np.exp(-x), color=A, lw=1.5)
    axh.set_ylim(0, 1.08); axh.set_yticks([0, 1])
    axh.set_xlabel("$x$"); axh.set_ylabel("density")
    axh.text(2.2, 0.55, "20,000 samples\nvs. $p(x)=e^{-x}$", fontsize=7.6)

    # (b) discrete
    axd = fig.add_subplot(gs[0, 1]); axb = fig.add_subplot(gs[1, 1])
    th = np.array([0.5, 0.3, 0.2]); names = ["mat", "sofa", "roof"]
    cols = [lm.BLUE, lm.GOLD, lm.PURPLE]
    edges = np.concatenate([[0], np.cumsum(th)])
    # staircase CDF on the integer positions 0, 1, 2 (mat, sofa, roof)
    axd.plot([-0.45, 0], [0, 0], color=A, lw=1.9)
    for j in range(3):
        right = j + 1 if j < 2 else 2.6
        axd.plot([j, right], [edges[j + 1]] * 2, color=A, lw=1.9)
        axd.plot([j, j], [edges[j], edges[j + 1]], color=A, lw=0.8, ls=":")
        axd.plot([j], [edges[j + 1]], "o", color=A, ms=3)
        axd.add_patch(plt.Rectangle((-0.62, edges[j]), 0.1, th[j], color=cols[j], alpha=0.85, lw=0,
                                    clip_on=False))
        axd.text(-0.7, (edges[j] + edges[j + 1]) / 2, names[j], ha="right", va="center",
                 fontsize=7.6, color=cols[j])
    u = 0.83
    axd.plot([-0.5, 2], [u, u], color=lm.CORAL, lw=0.8)
    axd.plot([2, 2], [u, 0], color=lm.CORAL, lw=0.8, ls=(0, (2, 1.5)))
    axd.plot([-0.5], [u], "o", color=lm.CORAL, ms=3.2, clip_on=False, zorder=5)
    axd.plot([2], [0], "v", color=lm.CORAL, ms=3.4, clip_on=False, zorder=5)
    axd.text(0.1, u + 0.035, "$u=0.83$", color=lm.CORAL, fontsize=7.8)
    axd.set_xlim(-0.5, 2.6); axd.set_ylim(0, 1.02)
    axd.set_xticks([0, 1, 2]); axd.set_xticklabels(names, fontsize=7.6)
    axd.set_yticks([0, 0.5, 0.8, 1]); axd.set_yticklabels(["0", "0.5", "0.8", "1"])
    axd.yaxis.tick_right(); axd.spines["left"].set_visible(False); axd.spines["right"].set_visible(True)
    axd.set_title("(b) categorical: which slice?", loc="left", fontsize=8.5)
    draws = np.searchsorted(np.cumsum(th), rng.random(20000), side="right")
    freq = np.bincount(draws, minlength=3) / 20000
    axb.bar(range(3), freq, width=0.55, color=cols, alpha=0.85)
    axb.plot(range(3), th, "_", color=lm.INK, ms=16, mew=1.2)
    for j in range(3):
        axb.text(j, freq[j] + 0.04, f"{freq[j]:.3f}", ha="center", fontsize=7.4)
    axb.set_xticks([0, 1, 2]); axb.set_xticklabels(names)
    axb.set_xlim(-0.5, 2.6); axb.set_ylim(0, 0.7); axb.set_yticks([0, 0.5])
    axb.yaxis.tick_right(); axb.spines["left"].set_visible(False); axb.spines["right"].set_visible(True)
    print("freq", freq)
    lm.save(fig, __file__, "ch08_inverse_cdf")


if __name__ == "__main__":
    fig_inverse()
