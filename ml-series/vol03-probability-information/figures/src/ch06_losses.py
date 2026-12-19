"""Chapter 6: loss functions are negative log-likelihoods.
Figures:
  ch06_regression_noise - a line fitted by least squares to synthetic data,
                          with the assumed Gaussian noise drawn at three x.
  ch06_robust           - Gaussian vs Laplace noise models on synthetic data
                          with two outliers; their negative log-densities.
Data are synthetic (seeded); fits are computed exactly (least squares) or
by numerical minimization (least absolute deviations)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def ls_fit(x, y):
    X = np.column_stack([x, np.ones_like(x)])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fig_regression_noise():
    rng = np.random.default_rng(6)
    n = 24
    x = np.sort(rng.uniform(0.3, 9.7, n))
    y = 0.6 * x + 1.5 + rng.normal(0, 0.7, n)
    w, b = ls_fit(x, y)
    s = np.sqrt(np.mean((y - (w * x + b)) ** 2))
    fig, ax = lm.figure("text", aspect=0.56)
    g = np.linspace(0, 10, 2)
    ax.plot(g, w * g + b, color=A, lw=1.6, zorder=3)
    for xi, yi in zip(x, y):
        ax.plot([xi, xi], [yi, w * xi + b], color=lm.GRAY, lw=0.6, zorder=1)
    ax.scatter(x, y, s=14, color="#333333", zorder=4, edgecolor="white", lw=0.4)
    for x0 in [2.0, 5.0, 8.0]:
        mu = w * x0 + b
        yy = np.linspace(mu - 3.2 * s, mu + 3.2 * s, 200)
        d = stats.norm.pdf(yy, mu, s)
        scale = 1.2 / d.max()
        ax.fill_betweenx(yy, x0, x0 + d * scale, color=lm.CORAL, alpha=0.22, lw=0, zorder=2)
        ax.plot(x0 + d * scale, yy, color=lm.CORAL, lw=1.1, zorder=2)
        ax.plot([x0, x0], [yy[0], yy[-1]], color=lm.CORAL, lw=0.6, zorder=2)
    lm.annotate(ax, r"$p(y \mid x) = \mathcal{N}(y \mid wx+b,\ \sigma^2)$", xy=(8.9, w * 8 + b + 0.4),
                xytext=(5.6, 0.55), color=lm.CORAL)
    lm.annotate(ax, r"mean $\hat y = wx + b$", xy=(3.4, w * 3.4 + b), xytext=(0.3, 6.6), color=A)
    lm.annotate(ax, "residual", xy=(x[3], (y[3] + w * x[3] + b) / 2), xytext=(1.5, 0.5), color="#555555")
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.5)
    ax.set_xlabel("input $x$"); ax.set_ylabel("target $y$")
    lm.save(fig, __file__, "ch06_regression_noise")
    print("fit", w, b, s)


def fig_robust():
    rng = np.random.default_rng(3)
    n = 18
    x = np.sort(rng.uniform(0.5, 9.5, n))
    y = 0.5 * x + 1.0 + rng.laplace(0, 0.3, n)
    y[-2] -= 4.5
    y[-1] -= 5.2
    w2, b2 = ls_fit(x, y)
    res = optimize.minimize(lambda p: np.abs(y - p[0] * x - p[1]).sum(), [w2, b2], method="Nelder-Mead",
                            options=dict(xatol=1e-8, fatol=1e-10, maxiter=5000))
    w1, b1 = res.x
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.4)
    ax = fig.add_subplot(gs[0])
    g = np.linspace(0, 10, 2)
    ax.scatter(x[:-2], y[:-2], s=14, color="#333333", zorder=4, edgecolor="white", lw=0.4)
    ax.scatter(x[-2:], y[-2:], s=22, color=lm.GOLD, zorder=4, edgecolor="#333333", lw=0.5)
    ax.plot(g, w2 * g + b2, color=lm.BLUE, lw=1.5)
    ax.plot(g, w1 * g + b1, color=lm.CORAL, lw=1.5)
    ax.text(9.9, w1 * 9.9 + b1 + 0.35, "Laplace noise\n(absolute error)", color=lm.CORAL, fontsize=7.5, ha="right", va="bottom")
    ax.text(9.9, w2 * 9.9 + b2 - 0.6, "Gaussian noise\n(squared error)", color=lm.BLUE, fontsize=7.5, ha="right", va="top")
    ax.text(x[-2] - 0.3, y[-2] - 0.1, "outliers", color=lm.GOLD, fontsize=7.5, ha="right", va="center")
    ax.set_xlim(0, 10); ax.set_ylim(-1.5, 7.2)
    ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=1)
    ax.set_title("(a) two noise models, two lines", fontsize=8.5, loc="left")
    r = np.linspace(-4, 4, 400)
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(r, stats.norm.pdf(r), color=lm.BLUE, lw=1.4)
    ax2.plot(r, stats.laplace.pdf(r, scale=1 / np.sqrt(2)), color=lm.CORAL, lw=1.4)
    ax2.set_xlabel("noise $\\varepsilon$", labelpad=1); ax2.set_yticks([0, 0.4, 0.8])
    ax2.text(1.2, 0.55, "Laplace", color=lm.CORAL, fontsize=7.5)
    ax2.text(1.5, 0.27, "Gaussian", color=lm.BLUE, fontsize=7.5)
    ax2.set_title("(b) noise densities", fontsize=8.5, loc="left")
    ax3 = fig.add_subplot(gs[2])
    ng = -stats.norm.logpdf(r) + stats.norm.logpdf(0)
    nl = -stats.laplace.logpdf(r, scale=1 / np.sqrt(2)) + stats.laplace.logpdf(0, scale=1 / np.sqrt(2))
    ax3.plot(r, ng, color=lm.BLUE, lw=1.4)
    ax3.plot(r, nl, color=lm.CORAL, lw=1.4)
    ax3.set_ylim(0, 8); ax3.set_xlabel("residual $r$", labelpad=1)
    ax3.text(-1.2, 6.6, r"$r^2/2$", color=lm.BLUE, fontsize=8)
    ax3.text(2.1, 1.8, r"$\sqrt{2}\,|r|$", color=lm.CORAL, fontsize=8)
    ax3.set_title(r"(c) loss $=-\log p$ (shifted)", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_robust")
    print("LS", w2, b2, "LAD", w1, b1)


if __name__ == "__main__":
    fig_regression_noise()
    fig_robust()
