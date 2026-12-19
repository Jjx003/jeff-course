"""Chapter 3: discrete counting distributions.
Figures:
  ch03_bernoulli_var  (margin) variance theta(1-theta) of a Bernoulli variable
  ch03_binomial       binomial PMFs for three (n, theta) settings, mean +- sd
  ch03_poisson_limit  Bin(n, lambda/n) approaching Pois(lambda) as n grows
  ch03_horsekicks     Bortkiewicz's horse-kick data (real, classic 10-corps
                      table) against the Poisson prediction
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_bernoulli_var():
    th = np.linspace(0, 1, 400)
    fig, ax = lm.figure("margin", aspect=0.78)
    ax.fill_between(th, 0, th * (1 - th), color=A, alpha=0.12, lw=0)
    ax.plot(th, th * (1 - th), color=A, lw=1.6)
    ax.plot([0.5, 0.5], [0, 0.25], color=lm.CORAL, lw=0.8, ls=(0, (2, 2)))
    ax.scatter([0.5], [0.25], color=lm.CORAL, s=12, zorder=4)
    ax.text(0.5, 0.268, r"max $\frac{1}{4}$ at $\theta=\frac{1}{2}$", ha="center",
            fontsize=7, color=lm.CORAL)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "½", "1"])
    ax.set_yticks([0, 0.25]); ax.set_yticklabels(["0", "¼"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.31)
    ax.set_xlabel(r"$\theta$", labelpad=1)
    ax.set_ylabel(r"$\theta(1-\theta)$", labelpad=1)
    ax.tick_params(labelsize=7)
    lm.save(fig, __file__, "ch03_bernoulli_var")


def fig_binomial():
    settings = [(10, 0.5), (10, 0.15), (40, 0.15)]
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.15), sharey=True)
    for ax, (n, th), lab in zip(axes, settings, "abc"):
        k = np.arange(0, n + 1)
        p = stats.binom.pmf(k, n, th)
        mu, sd = n * th, np.sqrt(n * th * (1 - th))
        ax.bar(k, p, width=0.72 if n <= 10 else 0.8, color=A, alpha=0.88, zorder=3)
        y = 0.40
        ax.plot([mu, mu], [0, y], color=lm.CORAL, lw=1.0, ls=(0, (3, 2)), zorder=4)
        ax.annotate("", xy=(mu - sd, y), xytext=(mu + sd, y),
                    arrowprops=dict(arrowstyle="<->", color=lm.CORAL, lw=0.9))
        ax.text(max(mu, 3.3), y + 0.018, rf"$n\theta={mu:g}$, $\sigma={sd:.2f}$",
                ha="center", va="bottom", fontsize=7.5, color=lm.CORAL)
        xmax = 10 if n == 10 else 16
        ax.set_xlim(-0.7, xmax + 0.7)
        ax.set_xticks(range(0, xmax + 1, 2 if xmax <= 10 else 4))
        ax.set_ylim(0, 0.47)
        ax.set_xlabel("number of successes $k$")
        ax.set_title(rf"({lab}) $n={n},\ \theta={th:g}$", loc="left", fontsize=8.5)
    axes[0].set_ylabel(r"$\mathrm{Bin}(k\mid n,\theta)$")
    axes[2].text(15.8, 0.25, "($k>16$ omitted:\ntotal below 0.0001)", fontsize=7,
                 ha="right", color="#666666")
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch03_binomial")


def fig_poisson_limit():
    lam = 3.0
    ns = [6, 15, 60]
    k = np.arange(0, 13)
    pois = stats.poisson.pmf(k, lam)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.1), sharey=True)
    for ax, n, lab in zip(axes, ns, "abc"):
        b = stats.binom.pmf(k, n, lam / n)
        ax.bar(k, b, width=0.7, color=A, alpha=0.85, zorder=3)
        ax.plot(k, pois, "o", ms=3.6, color=lm.CORAL, zorder=5,
                markeredgecolor="white", markeredgewidth=0.5)
        kk = np.arange(0, n + 1)
        tv = 0.5 * np.abs(stats.binom.pmf(kk, n, lam / n)
                          - stats.poisson.pmf(kk, lam)).sum() \
            + 0.5 * stats.poisson.sf(n, lam)
        ax.text(12.4, 0.30, f"largest gap in any\nevent's probability: {tv:.3f}",
                ha="right", va="top", fontsize=7, color="#555555")
        ax.set_title(rf"({lab}) $n={n}$, $\theta=3/{n}$", loc="left", fontsize=8.5)
        ax.set_xlim(-0.7, 12.7); ax.set_ylim(0, 0.34)
        ax.set_xticks(range(0, 13, 2))
        ax.set_xlabel("count $k$")
    axes[0].set_ylabel("probability")
    lm.annotate(axes[0], r"Poisson$(3)$", xy=(4, pois[4]), xytext=(6.3, 0.19),
                color=lm.CORAL)
    lm.annotate(axes[0], "binomial", xy=(5.35, 0.06), xytext=(7.0, 0.10),
                color=A)
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch03_poisson_limit")


def fig_horsekicks():
    k = np.arange(0, 5)
    obs = np.array([109, 65, 22, 3, 1])
    lam = (k * obs).sum() / obs.sum()          # 0.61
    pred = 200 * stats.poisson.pmf(k, lam)
    fig, ax = lm.figure("text", aspect=0.40)
    w = 0.36
    ax.bar(k - w / 2, obs, width=w, color=A, alpha=0.9, zorder=3, label="observed")
    ax.bar(k + w / 2, pred, width=w, color=lm.CORAL, alpha=0.85, zorder=3,
           label="Poisson")
    for kk, o, p in zip(k, obs, pred):
        ax.text(kk - w / 2, o + 2.5, f"{o}", ha="center", fontsize=7.5, color=A)
        ax.text(kk + w / 2, p + 2.5, f"{p:.1f}", ha="center", fontsize=7.5,
                color=lm.CORAL)
    ax.set_xticks(k)
    ax.set_xlabel("deaths from horse kicks in one corps in one year")
    ax.set_ylabel("number of corps-years")
    ax.set_ylim(0, 128)
    ax.text(4.45, 112, "observed (of 200)", color=A, ha="right", fontsize=8)
    ax.text(4.45, 98, rf"Poisson with $\lambda={lam:.2f}$: $200\,e^{{-\lambda}}\lambda^k/k!$",
            color=lm.CORAL, ha="right", fontsize=8)
    lm.save(fig, __file__, "ch03_horsekicks")
    print("horse kicks lambda", lam, "pred", pred.round(2))


if __name__ == "__main__":
    fig_bernoulli_var()
    fig_binomial()
    fig_poisson_limit()
    fig_horsekicks()
