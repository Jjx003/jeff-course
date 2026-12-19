"""Chapter 6: the likelihood function.
Figures:
  ch06_flip_table  - binomial probabilities P(k | theta) for N = 10 as a
                     table; a column is a distribution, a row is a likelihood.
  ch06_gauss_fit   - ten synthetic measurements, three candidate Gaussians and
                     the log-likelihood surface over (mu, sigma).
  ch06_tank_lik    - (margin) likelihood of the German-tank data as a
                     function of the total N: a cliff at the largest serial.
All curves are computed exactly from the formulas in the chapter."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, special
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_flip_table():
    N = 10
    th = np.linspace(0, 1, 201)
    ks = np.arange(N + 1)
    P = stats.binom.pmf(ks[:, None], N, th[None, :])
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.32, hspace=0.75)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(P, origin="lower", aspect="auto", extent=[0, 1, -0.5, N + 0.5],
                   cmap=lm.cmap(), vmin=0, vmax=0.42, interpolation="nearest")
    # highlight a column (theta = 0.5) and a row (k = 7)
    ax.add_patch(plt.Rectangle((0.5 - 0.012, -0.5), 0.024, N + 1, fill=False, ec=lm.PURPLE, lw=1.3))
    ax.add_patch(plt.Rectangle((0.0, 6.5), 1.0, 1.0, fill=False, ec=lm.CORAL, lw=1.3))
    ax.set_xlabel(r"parameter $\theta$ (probability of heads)")
    ax.set_ylabel(r"number of heads $k$ in $N=10$ flips")
    ax.set_yticks(range(0, 11, 2))
    box = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85)
    ax.text(0.53, 9.0, r"fix $\theta=0.5$", color=lm.PURPLE, fontsize=8, va="center", bbox=box)
    ax.text(0.04, 5.75, "fix $k=7$ (what we saw)", color=lm.CORAL, fontsize=8, va="center", bbox=box)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label(r"$P(k \mid \theta)$", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.4)
    ax.set_title("(a) one table, two ways to read it", fontsize=9, loc="left")
    # (b) column: a distribution over k
    axb = fig.add_subplot(gs[0, 1])
    pm = stats.binom.pmf(ks, N, 0.5)
    axb.bar(ks, pm, width=0.65, color=lm.PURPLE, alpha=0.85)
    axb.bar([7], [pm[7]], width=0.65, color=lm.CORAL)
    axb.set_xticks(range(0, 11, 2)); axb.set_xlabel("$k$", labelpad=1)
    axb.set_yticks([0, 0.1, 0.2])
    axb.set_title(r"(b) a column: distribution over $k$, sums to 1", fontsize=8.5, loc="left")
    # (c) row: likelihood over theta
    axc = fig.add_subplot(gs[1, 1])
    L = stats.binom.pmf(7, N, th)
    axc.fill_between(th, 0, L, color=lm.CORAL, alpha=0.2, lw=0)
    axc.plot(th, L, color=lm.CORAL)
    axc.axvline(0.7, color="#555555", lw=0.7, ls=(0, (3, 2)))
    axc.scatter([0.5], [stats.binom.pmf(7, N, 0.5)], color=lm.PURPLE, s=16, zorder=5)
    axc.text(0.75, 0.262, r"peak at $\theta=0.7$", fontsize=7.5, color="#444444")
    axc.text(0.03, 0.17, "area $=1/11$,\nnot 1", fontsize=7.5, color=lm.CORAL)
    axc.set_xlabel(r"$\theta$", labelpad=1); axc.set_yticks([0, 0.1, 0.2])
    axc.set_xlim(0, 1); axc.set_ylim(0, 0.3)
    axc.set_title(r"(c) a row: likelihood $L(\theta)$, a curve over $\theta$", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_flip_table")


DATA = np.array([4.1, 4.8, 5.3, 5.6, 6.0, 6.2, 6.6, 7.1, 7.5, 8.4])


def loglik(mu, s, x=DATA):
    return np.sum(stats.norm.logpdf(x[:, None, None] if np.ndim(mu) else x, mu, s), axis=0)


def fig_gauss_fit():
    x = DATA
    mu_hat, s_hat = x.mean(), x.std()
    cands = [(mu_hat, s_hat, A, "MLE"), (4.9, s_hat, lm.BLUE, "shifted"), (mu_hat, 2.6, lm.GOLD, "too wide")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                                  gridspec_kw=dict(width_ratios=[1.05, 1.0], wspace=0.38))
    g = np.linspace(1.5, 11, 400)
    for mu, s, c, name in cands[::-1]:
        ll = np.sum(stats.norm.logpdf(x, mu, s))
        ax.plot(g, stats.norm.pdf(g, mu, s), color=c, lw=1.6 if name == "MLE" else 1.2)
    ax.scatter(x, np.full_like(x, -0.012), marker="|", s=60, color="#222222", lw=1.1, clip_on=False)
    for xi in x:
        ax.plot([xi, xi], [0, stats.norm.pdf(xi, mu_hat, s_hat)], color=A, lw=0.5, alpha=0.6)
    ax.set_ylim(-0.02, 0.4); ax.set_xlim(1.0, 11.5)
    ax.set_yticks([0, 0.2]); ax.set_xlabel("measurement $x$", labelpad=1)
    lab = {"MLE": (7.6, 0.31, "left"), "shifted": (1.2, 0.27, "left"), "too wide": (9.0, 0.115, "left")}
    for mu, s, c, name in cands:
        ll = np.sum(stats.norm.logpdf(x, mu, s))
        tx, ty, ha = lab[name]
        ax.text(tx, ty, f"{name}\n" + fr"$\ell={ll:.1f}$", color=c, fontsize=7.2, ha=ha, va="center",
                linespacing=1.0)
    ax.set_title("(a) three candidate fits", fontsize=8.5, loc="left")
    # (b) surface
    mus = np.linspace(3.8, 8.6, 220); ss = np.linspace(0.5, 3.4, 220)
    M, S = np.meshgrid(mus, ss)
    LL = np.sum(stats.norm.logpdf(x[:, None, None], M[None], S[None]), axis=0)
    top = LL.max()
    d = np.array([64, 32, 16, 8, 4, 2, 1, 0.5])
    ax2.contourf(M, S, LL, levels=np.append(top - d, top + 0.01), cmap=lm.cmap(), alpha=0.9, extend="min")
    ax2.contour(M, S, LL, levels=top - d, colors="white", linewidths=0.45, linestyles="solid")
    for mu, s, c, name in cands:
        ax2.scatter([mu], [s], color=c, s=40 if name == "MLE" else 22, marker="*" if name == "MLE" else "o",
                    edgecolor="white", lw=0.5, zorder=5)
    lm.annotate(ax2, r"$(\hat\mu, \hat\sigma)$", xy=(mu_hat, s_hat), xytext=(7.2, 0.75), color="#222222")
    ax2.set_xlabel(r"$\mu$", labelpad=1); ax2.set_ylabel(r"$\sigma$", labelpad=1)
    ax2.set_title(r"(b) log-likelihood $\ell(\mu,\sigma)$", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_gauss_fit")
    print("mu_hat", mu_hat, "s_hat", s_hat, "s2", x.var(), "unbiased", x.var(ddof=1))
    for mu, s, c, name in cands:
        print(name, mu, s, np.sum(stats.norm.logpdf(x, mu, s)))


def fig_tank_lik():
    k, m = 5, 245
    Ns = np.arange(200, 501)
    L = np.where(Ns >= m, np.exp(-special.gammaln(Ns + 1) + special.gammaln(k + 1) + special.gammaln(Ns - k + 1)), 0.0)
    L = L / L.max()
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["margin"], 1.35))
    ax.fill_between(Ns, 0, L, color=lm.CORAL, alpha=0.2, lw=0, step="mid")
    ax.plot(Ns, L, color=lm.CORAL, lw=1.3, drawstyle="steps-mid")
    ax.axvline(m, color="#555555", lw=0.6, ls=(0, (3, 2)))
    ax.text(m + 14, 0.9, "largest serial\n$m=245$", fontsize=7, va="top")
    ax.set_xlabel("total tanks $N$", fontsize=7.5, labelpad=1)
    ax.set_ylabel("likelihood\n(rel. to max)", fontsize=7)
    ax.set_xticks([200, 300, 400, 500]); ax.set_yticks([0, 1])
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, 1.08); ax.set_xlim(200, 500)
    lm.save(fig, __file__, "ch06_tank_lik")


if __name__ == "__main__":
    fig_flip_table()
    fig_gauss_fit()
    fig_tank_lik()
