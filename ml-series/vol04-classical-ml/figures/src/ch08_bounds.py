"""Chapter 8: concentration and the union bound.
ch08_hoeffding: how the average of N Bernoulli(0.2) losses concentrates, and
  its exact tail probability compared with the Chebyshev and Hoeffding bounds.
ch08_union: 'misleading samples' for 100 hypotheses x 60 datasets; unrelated
  hypotheses vs. threshold classifiers in the two-Gaussian world of Chapter 1.
All curves are exact binomial computations or seeded simulations."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.stats import binom, norm
import lmstyle as lm

lm.setup(accent="A93226")


def tail(N, mu, eps):
    """Exact P(|mean - mu| >= eps) for the mean of N Bernoulli(mu)."""
    k_hi = np.ceil(N * (mu + eps) - 1e-9)
    k_lo = np.floor(N * (mu - eps) + 1e-9)
    return binom.sf(k_hi - 1, N, mu) + binom.cdf(k_lo, N, mu)


def fig_hoeffding():
    mu, eps = 0.2, 0.05
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                            gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.08]))
    ax = axs[0]
    cols = [lm.GRAY, lm.BLUE, lm.ACCENT]
    for N, c, ytxt in zip([20, 100, 500], cols, [None, None, None]):
        k = np.arange(N + 1)
        p = binom.pmf(k, N, mu) * N          # density on the scale of the mean
        ax.plot(k / N, p, color=c, lw=1.4)
        ax.fill_between(k / N, p, color=c, alpha=0.10, lw=0)
    ax.axvspan(0, mu - eps, color=lm.GOLD, alpha=0.13, lw=0)
    ax.axvspan(mu + eps, 0.5, color=lm.GOLD, alpha=0.13, lw=0)
    ax.axvline(mu, color=lm.INK, lw=0.7, ls=":")
    ax.text(0.03, 21.5, "more than $\\varepsilon$\nbelow", fontsize=7.5, color=lm.WARN)
    ax.text(0.47, 21.5, "more than $\\varepsilon$\nabove", fontsize=7.5, color=lm.WARN, ha="right")
    ax.text(0.305, 4.2, "$N=20$", color=lm.GRAY, fontsize=8)
    ax.text(0.265, 8.6, "$N=100$", color=lm.BLUE, fontsize=8)
    ax.text(0.232, 17.5, "$N=500$", color=lm.ACCENT, fontsize=8)
    ax.text(mu + 0.006, 25.4, "$R(h)=0.2$", fontsize=7.5, ha="left", color=lm.INK)
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 27)
    ax.set_xlabel("training error $\\hat R_N(h)$ of one fixed $h$")
    ax.set_ylabel("probability density")
    ax.set_yticks([])
    ax.set_title("(a) the average settles around the risk", fontsize=8.5, loc="left")

    ax = axs[1]
    Ns = np.arange(20, 2001, 20)
    exact = np.array([tail(N, mu, eps) for N in Ns])
    cheb = np.minimum(mu * (1 - mu) / (Ns * eps ** 2), 1)
    hoef = np.minimum(2 * np.exp(-2 * Ns * eps ** 2), 1)
    ax.plot(Ns, cheb, color=lm.PURPLE, lw=1.5, ls=(0, (4, 2)))
    ax.plot(Ns, hoef, color=lm.GREEN, lw=1.8)
    ax.plot(Ns, exact, color=lm.ACCENT, lw=1.3, alpha=0.9)
    ax.set_yscale("log"); ax.set_ylim(1e-9, 2)
    ax.set_xlim(0, 2000)
    ax.text(1990, 0.12, "Chebyshev: $\\propto 1/N$", color=lm.PURPLE, fontsize=8, ha="right")
    ax.text(1180, 2.2e-5, "Hoeffding:\n$2e^{-2N\\varepsilon^2}$", color=lm.GREEN, fontsize=8)
    lm.annotate(ax, "exact\nprobability", (700, tail(700, mu, eps)), (90, 3.0e-8), color=lm.ACCENT)
    ax.set_xlabel("number of examples $N$")
    ax.set_ylabel("$\\Pr(|\\hat R_N - R| \\geq 0.05)$")
    ax.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8])
    ax.set_title("(b) the chance of a misleading sample", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_hoeffding")


def fig_union():
    rng = np.random.default_rng(3)
    N, M, D, eps = 200, 100, 60, 0.075
    # (a) unrelated hypotheses: each makes its own independent mistakes, risk 0.3
    R = 0.3
    L = rng.random((M, D, N)) < R
    bad_a = np.abs(L.mean(2) - R) >= eps - 1e-9
    # (b) threshold classifiers in the world of Chapter 1
    ts = np.linspace(-2, 2, M)
    Rt = 0.5 * (1 - norm.cdf(ts + 1)) + 0.5 * norm.cdf(ts - 1)
    bad_b = np.zeros((M, D), bool)
    for j in range(D):
        y = rng.integers(0, 2, N); x = rng.normal(2 * y - 1, 1)
        emp = ((x[None, :] > ts[:, None]).astype(int) != y[None, :]).mean(1)
        bad_b[:, j] = np.abs(emp - Rt) >= eps - 1e-9
    print("cells bad: %.3f %.3f; datasets with any bad: %.3f %.3f"
          % (bad_a.mean(), bad_b.mean(), bad_a.any(0).mean(), bad_b.any(0).mean()))

    fig, axs = plt.subplots(2, 2, figsize=(lm.WIDTHS["wide"], 3.05),
                            gridspec_kw=dict(height_ratios=[1, 0.07], hspace=0.12, wspace=0.12))
    cm = ListedColormap(["#F4F5F7", lm.ACCENT])
    for k, (bad, title) in enumerate([(bad_a, "(a) 100 unrelated hypotheses"),
                                      (bad_b, "(b) 100 threshold classifiers")]):
        ax = axs[0, k]
        ax.imshow(bad, cmap=cm, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=8.5, loc="left")
        if k == 0:
            ax.set_ylabel("hypotheses $h$")
        else:
            ax.set_ylabel("$t$ from $-2$ (top) to $2$", fontsize=8)
        sub = axs[1, k]
        anyb = bad.any(0)
        sub.imshow(anyb[None, :], cmap=ListedColormap(["#DDE6D8", lm.GOLD]), aspect="auto",
                   interpolation="nearest", vmin=0, vmax=1)
        sub.set_xticks([]); sub.set_yticks([])
        for s in sub.spines.values():
            s.set_visible(False)
        sub.set_xlabel("60 training sets ($N=200$): %d%% mislead some $h$"
                       % round(100 * anyb.mean()), fontsize=7.8)
    lm.save(fig, __file__, "ch08_union")


if __name__ == "__main__":
    fig_hoeffding()
    fig_union()
