"""Chapter 3: the Beta distribution and conjugate updating.
Figures:
  ch03_beta_gallery  Beta(a, b) densities: (a) a = b growing, (b) lopsided,
                     (c) a, b < 1
  ch03_conjugate     a click-through-rate example: prior Beta(3, 57), data
                     12 clicks in 100 visits, posterior Beta(15, 145)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_beta_gallery():
    th = np.linspace(0.0005, 0.9995, 800)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.2), sharey=False)
    ax = axes[0]
    cols = [lm.GRAY, lm.GOLD, lm.BLUE, A]
    for (a, b), c, (x, y) in zip([(1, 1), (2, 2), (5, 5), (20, 20)], cols,
                                 [(0.86, 1.12), (0.05, 1.62), (0.75, 1.9), (0.63, 4.6)]):
        ax.plot(th, stats.beta.pdf(th, a, b), color=c, lw=1.6)
        ax.text(x, y, f"({a},{b})", color=c, fontsize=7.5)
    ax.set_title(r"(a) $a=b$: centred, sharpening", loc="left", fontsize=8.5)
    ax.set_ylabel(r"$\mathrm{Beta}(\theta\mid a,b)$")

    ax = axes[1]
    for (a, b), c, (x, y) in zip([(2, 8), (8, 2), (3, 6), (30, 60)],
                                 [lm.CORAL, lm.PURPLE, lm.GOLD, A],
                                 [(0.015, 3.85), (0.70, 3.85), (0.47, 2.0), (0.42, 5.4)]):
        ax.plot(th, stats.beta.pdf(th, a, b), color=c, lw=1.6)
        ax.text(x, y, f"({a},{b})", color=c, fontsize=7.5)
    ax.annotate("same mean $\\frac{1}{3}$,\n10 times the counts", xy=(0.36, 7.6),
                xytext=(0.55, 6.6), fontsize=7, color=A,
                arrowprops=dict(arrowstyle="-|>", color=A, lw=0.7))
    ax.set_title(r"(b) $a\neq b$: leaning", loc="left", fontsize=8.5)

    ax = axes[2]
    for (a, b), c, (x, y) in zip([(0.5, 0.5), (0.3, 0.9)],
                                 [A, lm.CORAL],
                                 [(0.4, 0.95), (0.1, 3.4)]):
        ax.plot(th, stats.beta.pdf(th, a, b), color=c, lw=1.6)
        ax.text(x, y, f"({a},{b})", color=c, fontsize=7.5)
    ax.set_title(r"(c) $a,b<1$: pushed to the edges", loc="left", fontsize=8.5)
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 8.5 if ax is not axes[2] else 4.25)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel(r"$\theta$")
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch03_beta_gallery")
    print("peak beta(30,60)", stats.beta.pdf(1/3 - 1/88, 30, 60))


def fig_conjugate():
    a0, b0 = 3, 57
    k, n = 12, 100
    th = np.linspace(0, 0.3, 800)
    prior = stats.beta.pdf(th, a0, b0)
    lik = stats.beta.pdf(th, k + 1, n - k + 1)    # likelihood rescaled to area 1
    post = stats.beta.pdf(th, a0 + k, b0 + n - k)
    fig, ax = lm.figure("text", aspect=0.52)
    ax.fill_between(th, 0, prior, color=lm.GRAY, alpha=0.15, lw=0)
    ax.plot(th, prior, color=lm.GRAY, lw=1.5)
    ax.plot(th, lik, color=lm.BLUE, lw=1.5, ls=(0, (4, 2)))
    ax.fill_between(th, 0, post, color=A, alpha=0.18, lw=0)
    ax.plot(th, post, color=A, lw=2.0)
    mp, ml, mq = a0 / (a0 + b0), k / n, (a0 + k) / (a0 + b0 + n)
    for m, c, f in [(mp, lm.GRAY, prior), (ml, lm.BLUE, lik), (mq, A, post)]:
        ax.plot([m, m], [0, np.interp(m, th, f)], color=c, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.004, 17.6, "prior  Beta(3, 57)\nmean 0.05", color="#666666", fontsize=7.5)
    lm.annotate(ax, "likelihood of 12 clicks in 100\n(rescaled to area 1)\npeaks at 0.12",
                xy=(0.15, np.interp(0.15, th, lik)), xytext=(0.185, 8.5), color=lm.BLUE)
    lm.annotate(ax, "posterior  Beta(15, 145)\nmean 0.094", xy=(0.106, np.interp(0.106, th, post)),
                xytext=(0.14, 16.0), color=A)
    ax.set_xlim(0, 0.3); ax.set_ylim(0, 21)
    ax.set_xlabel(r"click-through rate $\theta$")
    ax.set_ylabel("density")
    lm.save(fig, __file__, "ch03_conjugate")
    print("peaks", prior.max(), lik.max(), post.max())


if __name__ == "__main__":
    fig_beta_gallery()
    fig_conjugate()
