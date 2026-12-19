"""Chapter 5: predictive distributions and the evidence.
Figures:
  ch05_reviews     three sellers (8/8, 47/49, 280/300 positive reviews):
                   Beta posteriors under a uniform prior, raw rates vs
                   predictive probabilities (k+1)/(n+2)
  ch05_predictive  successes in the next 20 trials after 3 of 4: plug-in
                   Binomial(20, 0.75) vs posterior predictive
                   (beta-binomial with posterior Beta(4, 2))
  ch05_occam       evidence p(k | M) for k heads in 20 flips under M0 (fair
                   coin) and M1 (unknown bias, uniform prior), and the Bayes
                   factor
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from math import comb
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_reviews():
    sellers = [("A", 8, 8, lm.CORAL), ("B", 47, 49, A), ("C", 280, 300, lm.BLUE)]
    th = np.linspace(0.55, 1.0, 1200)
    fig, ax = lm.figure("text", aspect=0.6)
    for name, k, n, c in sellers:
        y = stats.beta.pdf(th, k + 1, n - k + 1)
        ax.fill_between(th, y, color=c, alpha=0.12, lw=0)
        ax.plot(th, y, color=c, lw=1.7)
        pm = (k + 1) / (n + 2)
        ax.plot([pm, pm], [0, stats.beta.pdf(pm, k + 1, n - k + 1)], color=c, lw=1.0, ls="--")
        print(name, k, n, "raw", k / n, "pred", pm)
    ax.text(0.70, 9.0, "A: 8 of 8\nraw 100%\npredict 90.0%", color=lm.CORAL, fontsize=7.4, ha="left")
    lm.annotate(ax, "", xy=(0.88, 3.3), xytext=(0.76, 8.3), color=lm.CORAL)
    ax.text(0.80, 11.0, "B: 47 of 49\nraw 95.9%\npredict 94.1%", color=A, fontsize=7.4, ha="left")
    ax.text(0.80, 22.5, "C: 280 of 300\nraw 93.3%\npredict 93.0%", color=lm.BLUE, fontsize=7.4, ha="left")
    ax.set_xlim(0.55, 1.0)
    ax.set_ylim(0, 30)
    ax.set_xlabel(r"seller's true rate of happy customers $\theta$")
    ax.set_ylabel("posterior density")
    fig.tight_layout()
    lm.save(fig, __file__, "ch05_reviews")


def fig_predictive():
    m = 20
    k = np.arange(m + 1)
    bb = stats.betabinom.pmf(k, m, 4, 2)
    bi = stats.binom.pmf(k, m, 0.75)
    fig, ax = lm.figure("text", aspect=0.55)
    w = 0.4
    ax.bar(k - w / 2, bi, width=w, color=lm.GRAY, alpha=0.8)
    ax.bar(k + w / 2, bb, width=w, color=A, alpha=0.9)
    ax.text(6.0, 0.17, "plug-in: Binomial$(20,\\ 0.75)$\nsd 1.9, $P(\\leq 10)=0.014$", color=lm.GRAY, fontsize=7.6)
    ax.text(6.0, 0.115, "posterior predictive\nsd 4.1, $P(\\leq 10)=0.245$", color=A, fontsize=7.6)
    ax.set_xlim(-0.8, 20.8)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("successes in the next 20 trials")
    ax.set_ylabel("probability")
    fig.tight_layout()
    lm.save(fig, __file__, "ch05_predictive")
    print("bb sd", np.sqrt((k**2*bb).sum()-(k*bb).sum()**2), "P<=10", bb[:11].sum(), bi[:11].sum())


def fig_occam():
    n = 20
    k = np.arange(n + 1)
    e0 = np.array([comb(n, i) for i in k]) / 2 ** n
    e1 = np.full(n + 1, 1 / (n + 1))
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    win = e0 > e1
    ax.axvspan(k[win].min() - 0.5, k[win].max() + 0.5, color=lm.GOLD, alpha=0.13, lw=0)
    ax.bar(k, e0, width=0.7, color=lm.PURPLE, alpha=0.85)
    ax.step(np.r_[k - 0.5, n + 0.5], np.r_[e1, e1[-1]], where="post", color=lm.CORAL, lw=1.6)
    ax.text(14.2, 0.155, "$M_0$: fair coin", color=lm.PURPLE, fontsize=7.8)
    ax.text(15.2, 0.066, "$M_1$: any bias\n(uniform prior)", color=lm.CORAL, fontsize=7.8)
    ax.text(10, 0.205, "$M_0$ wins here", color=lm.GOLD, fontsize=7.6, ha="center",
            fontweight="bold")
    ax.set_ylim(0, 0.225)
    ax.set_xlim(-0.8, 20.8)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("heads in 20 flips, $k$")
    ax.set_ylabel("evidence $p(k\\mid M)$")
    ax.set_title("(a) how each model spreads its bets", loc="left", fontsize=8.2)
    ax = axes[1]
    bf = e0 / e1
    ax.axhline(1, color=lm.GRAY, lw=0.8)
    ax.plot(k, bf, "o-", color=lm.INK, ms=3, lw=1.1)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 10)
    ax.set_xlim(-0.8, 20.8)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("heads in 20 flips, $k$")
    ax.set_ylabel("Bayes factor $M_0 : M_1$")
    ax.text(10, 5.5, "3.7", ha="center", fontsize=7.4)
    ax.text(0.6, 1.5, "favours $M_0$", fontsize=7.2, color=lm.PURPLE)
    ax.text(10, 0.3, "favours $M_1$", fontsize=7.2, color=lm.CORAL, va="top", ha="center")
    ax.set_title("(b) the ratio, on a log scale", loc="left", fontsize=8.2)
    fig.tight_layout(w_pad=1.6)
    lm.save(fig, __file__, "ch05_occam")
    print("M0 wins for k in", k[win].min(), k[win].max(), "BF10", bf[10], "BF k=3", bf[3], "BF0", bf[0])


if __name__ == "__main__":
    fig_reviews()
    fig_predictive()
    fig_occam()
