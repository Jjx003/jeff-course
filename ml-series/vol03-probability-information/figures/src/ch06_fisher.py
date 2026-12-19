"""Chapter 6: Fisher information.
Figure ch06_fisher: (a) Bernoulli log-likelihoods (relative to their peak)
for N = 10, 100, 1000 flips with 30% heads, with the quadratic approximation
-N I(theta_hat) (theta - theta_hat)^2 / 2; (b) the exact sampling distribution
of theta_hat = k/N for N = 100, theta = 0.3, against N(theta, theta(1-theta)/N)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_fisher():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.1),
                                  gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.33))
    th = np.linspace(0.005, 0.995, 2000)
    th_hat = 0.3
    I = 1 / (th_hat * (1 - th_hat))
    for N, col in [(10, lm.GOLD), (100, lm.BLUE), (1000, A)]:
        k = th_hat * N
        ll = k * np.log(th) + (N - k) * np.log(1 - th)
        ll0 = k * np.log(th_hat) + (N - k) * np.log(1 - th_hat)
        ax.plot(th, ll - ll0, color=col, lw=1.5)
        ax.plot(th, -N * I * (th - th_hat) ** 2 / 2, color=col, lw=0.8, ls=(0, (2.5, 1.5)))
    ax.set_xlim(0, 0.75); ax.set_ylim(-6, 0.4)
    ax.text(0.6, -0.95, "$N=10$", color=lm.GOLD, fontsize=7.5)
    ax.text(0.445, -2.5, "$N=100$", color=lm.BLUE, fontsize=7.5)
    lm.annotate(ax, "$N=1000$", xy=(0.345, -4.6), xytext=(0.47, -5.4), color=A)
    ax.set_xlabel(r"$\theta$", labelpad=1)
    ax.set_ylabel(r"$\ell(\theta)-\ell(\hat\theta)$", labelpad=1)
    ax.set_title("(a) sharper peaks with more data", fontsize=8.5, loc="left")
    N, theta = 100, 0.3
    ks = np.arange(0, N + 1)
    pm = stats.binom.pmf(ks, N, theta)
    ax2.bar(ks / N, pm * N, width=0.8 / N, color=lm.BLUE, alpha=0.7)
    g = np.linspace(0.1, 0.5, 400)
    ax2.plot(g, stats.norm.pdf(g, theta, np.sqrt(theta * (1 - theta) / N)), color=lm.CORAL, lw=1.4)
    ax2.set_xlim(0.12, 0.48)
    ax2.set_xlabel(r"$\hat\theta = k/N$ over repeated experiments", labelpad=1)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.text(0.355, 7.2, r"$\mathcal{N}\!\left(\theta, \frac{1}{N I(\theta)}\right)$", color=lm.CORAL, fontsize=8)
    ax2.set_title("(b) sampling distribution, $N=100$", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_fisher")


if __name__ == "__main__":
    fig_fisher()
