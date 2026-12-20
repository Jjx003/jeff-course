"""Chapter 8: rejection sampling.
Figures:
  ch08_rejection      (a) darts under the envelope M q(x) for an unnormalized
                      bimodal target p~(x); accepted darts lie under p~;
                      (b) histogram of accepted x values vs normalized target
  ch08_rejection_dim  acceptance rate in d dimensions for target N(0, I) and
                      proposal N(0, 1.1^2 I): exactly 1.1^(-d); circles are
                      simulated rates
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import quad
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def ptilde(x):
    return 0.6 * np.exp(-(x + 1.2) ** 2 / (2 * 0.45 ** 2)) + np.exp(-(x - 1.3) ** 2 / (2 * 0.7 ** 2))


S = 1.8
def q(x):
    return stats.norm.pdf(x, 0, S)


xs = np.linspace(-6, 6, 20001)
M = np.max(ptilde(xs) / q(xs)) * 1.0001
Z = quad(ptilde, -np.inf, np.inf)[0]


def fig_rejection():
    rng = np.random.default_rng(4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                                   gridspec_kw=dict(width_ratios=[1.45, 1]))
    x = np.linspace(-4.5, 4.5, 600)
    n = 700
    xp = rng.normal(0, S, n)
    up = rng.random(n) * M * q(xp)
    acc = up <= ptilde(xp)
    ax1.fill_between(x, ptilde(x), color=A, alpha=0.13, lw=0)
    ax1.plot(x, M * q(x), color=lm.CORAL, lw=1.4, ls="--")
    ax1.plot(x, ptilde(x), color=A, lw=1.8)
    ax1.scatter(xp[~acc], up[~acc], s=3.5, color=lm.GRAY, alpha=0.6, lw=0)
    ax1.scatter(xp[acc], up[acc], s=3.5, color=A, lw=0)
    ax1.set_xlim(-4.5, 4.5); ax1.set_ylim(0, M * q(0) * 1.08)
    ax1.set_xlabel("$x$")
    ax1.set_yticks([])
    ax1.set_title(f"(a) {acc.sum()} of {n} darts accepted", loc="left", fontsize=8.5)
    lm.annotate(ax1, r"envelope $M\,q(x)$", xy=(-2.2, M * q(-2.2)), xytext=(-4.35, 1.12),
                color=lm.CORAL)
    lm.annotate(ax1, r"target $\tilde p(x)$", xy=(2.3, ptilde(2.3)), xytext=(2.6, 1.0), color=A)
    print("M", M, "Z", Z, "acceptance Z/M", Z / M, "sim", acc.mean())

    # (b) many accepted samples
    N = 400_000
    xp = rng.normal(0, S, N)
    acc = rng.random(N) * M * q(xp) <= ptilde(xp)
    ax2.hist(xp[acc], bins=np.linspace(-4, 4, 41), density=True, color=lm.GRAY, alpha=0.55, ec="white", lw=0.4)
    ax2.plot(x, ptilde(x) / Z, color=A, lw=1.6)
    ax2.set_xlim(-4, 4); ax2.set_yticks([])
    ax2.set_xlabel("$x$")
    ax2.set_title("(b) accepted $x$'s vs. $\\tilde p / Z$", loc="left", fontsize=8.5)
    print("accepted fraction big run", acc.mean())
    fig.tight_layout(w_pad=1.4)
    lm.save(fig, __file__, "ch08_rejection")


def fig_dim():
    rng = np.random.default_rng(6)
    fig, ax = lm.figure("margin", aspect=1.0)
    d = np.arange(1, 101)
    ax.plot(d, 1.1 ** (-d), color=A, lw=1.6)
    for dd in [1, 10, 25, 50, 75]:
        N = 400_000
        xq = rng.normal(0, 1.1, (N, dd))
        # accept with prob p(x) / (M q(x)) = exp(-|x|^2/2 (1 - 1/1.1^2))
        ratio = np.exp(-0.5 * (xq ** 2).sum(1) * (1 - 1 / 1.1 ** 2))
        rate = (rng.random(N) < ratio).mean()
        ax.plot(dd, rate, "o", color=lm.CORAL, ms=3.2, mfc="white", mew=0.9)
        print("dim", dd, rate, 1.1 ** (-dd))
    ax.set_yscale("log")
    ax.set_xlabel("dimension $d$", fontsize=7.5)
    ax.set_ylabel("acceptance rate", fontsize=7.5)
    ax.set_yticks([1, 1e-2, 1e-4])
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, 100); ax.set_ylim(3e-5, 1.5)
    fig.tight_layout()
    lm.save(fig, __file__, "ch08_rejection_dim")


if __name__ == "__main__":
    fig_rejection()
    fig_dim()
