"""Chapter 8: importance sampling.
Figure ch08_importance:
  (a) target p = N(0,1), proposal q = N(4,1), the rare region x > 4
  (b) 2000 repetitions, N = 10,000 samples each: naive estimates of
      P(X > 4) versus importance-sampling estimates (weights exp(8 - 4x))
  (c) estimating E_p[X^2] = 1 with a too-narrow proposal N(0, 0.5^2)
      (infinite variance: running averages jump) versus a wide one N(0, 2^2)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_importance():
    rng = np.random.default_rng(11)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.35),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    ax = axes[0]
    x = np.linspace(-3.5, 7.5, 500)
    ax.axvspan(4, 7.5, color=lm.GOLD, alpha=0.15, lw=0)
    ax.fill_between(x, stats.norm.pdf(x), color=A, alpha=0.15, lw=0)
    ax.plot(x, stats.norm.pdf(x), color=A, lw=1.7)
    ax.plot(x, stats.norm.pdf(x, 4, 1), color=lm.CORAL, lw=1.5, ls="--")
    ax.set_xlim(-3.5, 7.5); ax.set_ylim(0, 0.5); ax.set_yticks([])
    ax.set_xticks([0, 4])
    ax.set_xlabel("$x$")
    ax.text(-0.0, 0.43, "$p$", color=A, ha="center", fontsize=9)
    ax.text(4.0, 0.43, "$q$", color=lm.CORAL, ha="center", fontsize=9)
    ax.text(6.35, 0.3, "rare\nregion\n$x>4$", color=lm.WARN, ha="center", fontsize=7.6)
    ax.set_title("(a) target and proposal", loc="left", fontsize=8.5)

    P = stats.norm.sf(4)
    N, R = 10_000, 2000
    naive = np.array([(rng.standard_normal(N) > 4).mean() for _ in range(R)])
    isv = []
    for _ in range(R):
        xs = rng.normal(4, 1, N)
        isv.append(np.mean((xs > 4) * np.exp(8 - 4 * xs)))
    isv = np.array(isv)
    ax = axes[1]
    vals, cnts = np.unique(naive, return_counts=True)
    ax.bar(vals * 1e5, cnts / R, width=1.6, color=lm.GRAY, alpha=0.7)
    lo, hi = isv.min() * 1e5, isv.max() * 1e5
    ax.bar((lo + hi) / 2, 1.0, width=max(hi - lo, 0.9), color=A, alpha=0.9)
    print("IS range", lo, hi)
    ax.axvline(P * 1e5, color=lm.INK, lw=0.7, ls=":")
    ax.set_xlim(-2, 32); ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"estimate of $P(X>4)$, $\times 10^{-5}$")
    ax.set_ylabel("fraction of runs")
    ax.text(4.9, 0.81, f"naive: {np.mean(naive == 0):.0%} of runs\nsee no hits at all",
            fontsize=7.2, color=lm.GRAY, va="top")
    lm.annotate(ax, f"importance sampling:\nall runs in [{lo:.2f}, {hi:.2f}]", xy=(3.8, 0.95), xytext=(8, 0.88), color=A)
    # zoom: the actual spread of the 2000 importance-sampling estimates
    ins = ax.inset_axes([0.50, 0.16, 0.47, 0.30])
    ins.hist(isv * 1e5, bins=np.linspace(2.9, 3.45, 34), color=A, alpha=0.85, lw=0)
    ins.axvline(P * 1e5, color=lm.INK, lw=0.7, ls=":")
    ins.set_yticks([]); ins.set_xticks([3.0, 3.2, 3.4])
    ins.tick_params(labelsize=6.5, pad=1)
    ins.set_title("zoom on the green bar", fontsize=6.8, pad=2, color=A)
    for sp in ["left", "top", "right"]:
        ins.spines[sp].set_visible(False)
    ax.set_title("(b) 2000 runs, $N=10{,}000$", loc="left", fontsize=8.5)
    print("naive frac zero", np.mean(naive == 0), "naive sd", naive.std(), "IS mean sd", isv.mean(), isv.std(), "P", P)

    ax = axes[2]
    Nmax = 100_000
    n = np.arange(1, Nmax + 1)
    for s, col, lab in [(2.0, lm.BLUE, "wide $q$"), (0.5, lm.CORAL, "narrow $q$")]:
        for r in range(4):
            xs = rng.normal(0, s, Nmax)
            w = stats.norm.pdf(xs) / stats.norm.pdf(xs, 0, s)
            run = np.cumsum(w * xs ** 2) / n
            ax.plot(n, run, color=col, lw=0.9, alpha=0.85)
            print(lab, r, run[[99, 999, 9999, -1]])
    ax.axhline(1, color=lm.INK, lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_xlim(10, Nmax); ax.set_ylim(0, 2.0)
    ax.set_xlabel("number of samples $N$")
    ax.set_ylabel(r"estimate of $\mathbb{E}_p[X^2]$")
    ax.text(12, 1.93, "narrow\n" + r"$q=\mathcal{N}(0,0.5^2)$", color=lm.CORAL, fontsize=7.2, va="top")
    ax.text(12, 1.45, "wide\n" + r"$q=\mathcal{N}(0,2^2)$", color=lm.BLUE, fontsize=7.2, va="top")
    ax.set_title("(c) a proposal that is too narrow", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.0)
    lm.save(fig, __file__, "ch08_importance")


if __name__ == "__main__":
    fig_importance()
