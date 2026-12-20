"""Chapter 6: judging estimators.
Figures:
  ch06_darts          - bias vs variance as four simulated dart patterns.
  ch06_var_estimators - exact sampling distributions of three variance
                        estimators (divide by N-1, N, N+1) for N = 5 Gaussian
                        draws, and their exact mean squared errors vs N.
  ch06_shrinkage      - exact MSE of k/N and (k+1)/(N+2) for N = 10 flips.
  ch06_tank_sampling  - exact sampling distributions of the largest serial m
                        and of the unbiased estimator m(1 + 1/k) - 1.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, special
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_darts():
    rng = np.random.default_rng(8)
    specs = [("low bias,\nlow variance", (0, 0), 0.22, A),
             ("low bias,\nhigh variance", (0, 0), 0.62, lm.BLUE),
             ("high bias,\nlow variance", (0.65, 0.5), 0.22, lm.CORAL),
             ("high bias,\nhigh variance", (0.65, 0.5), 0.55, lm.PURPLE)]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["text"], 1.55))
    for ax, (title, c, s, col) in zip(axes, specs):
        for r, fc in zip([1.5, 1.0, 0.5], ["#F4F5F7", "#E9EBEF", "#DDE0E6"]):
            ax.add_patch(plt.Circle((0, 0), r, fc=fc, ec="#BBBBBB", lw=0.5))
        ax.plot([0], [0], marker="+", color="#222222", ms=7, mew=1.0)
        pts = rng.normal(c, s, size=(14, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=7, color=col, zorder=4, edgecolor="white", lw=0.3)
        m = pts.mean(0)
        ax.scatter([m[0]], [m[1]], s=34, marker="x", color="#222222", lw=1.0, zorder=5)
        ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75); ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=7.5, color=col, linespacing=1.0)
    lm.save(fig, __file__, "ch06_darts")


def fig_var_estimators():
    N = 5
    v = np.linspace(0.001, 3.2, 600)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.05),
                                  gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
    specs = [(N - 1, "$N-1$ (unbiased)", A), (N, "$N$ (MLE)", lm.BLUE), (N + 1, "$N+1$", lm.CORAL)]
    for d, name, col in specs:
        c = 1 / d
        dens = stats.chi2.pdf(v / c, N - 1) / c
        ax.plot(v, dens, color=col, lw=1.4)
        mean = c * (N - 1)
        ax.plot([mean, mean], [0, stats.chi2.pdf(mean / c, N - 1) / c], color=col, lw=0.8, ls=(0, (2, 1.5)))
    ax.axvline(1, color="#222222", lw=0.8)
    ax.text(1.05, 1.08, r"true $\sigma^2=1$", fontsize=7.5)
    lm.annotate(ax, "÷ $(N{+}1)$", xy=(0.52, 1.0), xytext=(1.55, 0.93), color=lm.CORAL)
    lm.annotate(ax, "÷ $N$ (MLE)", xy=(1.05, 0.52), xytext=(1.6, 0.68), color=lm.BLUE)
    lm.annotate(ax, "÷ $(N{-}1)$", xy=(1.5, 0.33), xytext=(1.95, 0.43), color=A)
    ax.set_xlim(0, 3.2); ax.set_ylim(0, 1.17)
    ax.set_xlabel(r"estimate of $\sigma^2$", labelpad=1); ax.set_yticks([0, 0.5, 1])
    ax.set_title("(a) sampling distributions, $N=5$", fontsize=8.5, loc="left")
    Ns = np.arange(2, 31)
    for off, col in [(-1, A), (0, lm.BLUE), (1, lm.CORAL)]:
        c = 1 / (Ns + off)
        mse = c ** 2 * (2 * (Ns - 1) + (Ns - 1) ** 2) - 2 * c * (Ns - 1) + 1
        ax2.plot(Ns, Ns * mse, color=col, lw=1.4)   # N x MSE: exact values
    ax2.axhline(2, color="#888888", lw=0.6, ls=(0, (2, 2)))
    ax2.set_xlim(2, 30); ax2.set_ylim(1.2, 4.1)
    ax2.set_xlabel("sample size $N$", labelpad=1)
    ax2.set_ylabel(r"$N \times$ MSE $/\sigma^4$", labelpad=1)
    ax2.text(5.5, 2.95, "÷ $(N{-}1)$", color=A, fontsize=7.5)
    lm.annotate(ax2, "÷ $N$ (MLE)", xy=(14, (2 * 14 - 1) / 14), xytext=(16.5, 1.4), color=lm.BLUE)
    ax2.text(5.5, 1.3, "÷ $(N{+}1)$", color=lm.CORAL, fontsize=7.5)
    ax2.set_title("(b) mean squared error", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_var_estimators")


def fig_shrinkage():
    N = 10
    th = np.linspace(0, 1, 400)
    mse_mle = th * (1 - th) / N
    var_l = N * th * (1 - th) / (N + 2) ** 2
    bias2_l = ((1 - 2 * th) / (N + 2)) ** 2
    mse_l = var_l + bias2_l
    fig, ax = lm.figure("text", aspect=0.46)
    ax.fill_between(th, mse_l, mse_mle, where=mse_l < mse_mle, color=A, alpha=0.12, lw=0)
    ax.plot(th, mse_mle, color=lm.BLUE, lw=1.6)
    ax.plot(th, mse_l, color=A, lw=1.8)
    ax.plot(th, var_l, color=A, lw=0.9, ls=(0, (3, 2)))
    ax.plot(th, bias2_l, color=lm.GOLD, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.5, 0.0262, "MLE $k/N$ (unbiased)", color=lm.BLUE, fontsize=7.5, ha="center")
    ax.text(0.5, 0.0185, r"$(k+1)/(N+2)$", color=A, fontsize=7.5, ha="center")
    ax.text(0.5, 0.0145, "its variance", color=A, fontsize=7, ha="center")
    ax.text(0.585, 0.0013, "its bias$^2$", color=lm.GOLD, fontsize=7)
    ax.text(0.5, 0.006, "shrinkage wins\nfor $0.14<\\theta<0.86$", color=A, fontsize=7, ha="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.029)
    ax.set_xlabel(r"true $\theta$"); ax.set_ylabel(f"MSE, $N={N}$")
    lm.save(fig, __file__, "ch06_shrinkage")


def fig_tank_sampling():
    Ntrue, k = 300, 5
    j = np.arange(k, Ntrue + 1)
    logp = special.gammaln(j) - special.gammaln(k) - special.gammaln(j - k + 1) \
        - (special.gammaln(Ntrue + 1) - special.gammaln(k + 1) - special.gammaln(Ntrue - k + 1))
    p = np.exp(logp)
    print("sum p", p.sum(), "E m", (p * j).sum())
    u = j * (k + 1) / k - 1
    fig, ax = lm.figure("text", aspect=0.42)
    # densities per unit of estimate
    ax.fill_between(j, 0, p, color=lm.BLUE, alpha=0.25, lw=0, step="mid")
    ax.plot(j, p, color=lm.BLUE, lw=1.2, drawstyle="steps-mid")
    du = (k + 1) / k
    ax.fill_between(u, 0, p / du, color=A, alpha=0.25, lw=0, step="mid")
    ax.plot(u, p / du, color=A, lw=1.2, drawstyle="steps-mid")
    Em = (p * j).sum()
    ax.axvline(Ntrue, color="#222222", lw=0.9)
    ax.text(Ntrue + 3, 0.0238, "true $N=300$", fontsize=7.5)
    ax.plot([Em, Em], [0, 0.0185], color=lm.BLUE, lw=0.8, ls=(0, (2, 1.5)))
    ax.text(Em - 4, 0.0195, f"mean {Em:.0f}", color=lm.BLUE, fontsize=7.5, ha="right")
    ax.text(150, 0.011, "largest serial $m$\n(the MLE)", color=lm.BLUE, fontsize=7.5)
    ax.text(316, 0.0168, "$m(1+1/k)-1$\n(unbiased)", color=A, fontsize=7.5)
    ax.set_xlim(100, 370); ax.set_ylim(0, 0.026)
    ax.set_xlabel("estimate of the total $N$ (from $k=5$ serial numbers)")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    lm.save(fig, __file__, "ch06_tank_sampling")


if __name__ == "__main__":
    fig_darts()
    fig_var_estimators()
    fig_shrinkage()
    fig_tank_sampling()
