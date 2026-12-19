"""Chapter 2: the law of large numbers.
Figure ch02_lln: (a) running averages of fair-die rolls, many independent runs,
with the +-2 sigma/sqrt(n) envelope; (b) the distribution of the average of n
rolls for n = 1, 10, 100, 1000 (exact, by repeated convolution)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(1713)
sigma = np.sqrt(35 / 12)


def fig_lln():
    N, R = 10_000, 25
    n = np.arange(1, N + 1)
    rolls = rng.integers(1, 7, size=(R, N))
    run = rolls.cumsum(1) / n
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(width_ratios=[1.55, 1]))
    ax = axes[0]
    env = 2 * sigma / np.sqrt(n)
    ax.fill_between(n, 3.5 - env, 3.5 + env, color=A, alpha=0.10, lw=0)
    ax.plot(n, 3.5 + env, color=A, lw=0.7, alpha=0.6)
    ax.plot(n, 3.5 - env, color=A, lw=0.7, alpha=0.6)
    for r in range(1, R):
        ax.plot(n, run[r], color=lm.GRAY, lw=0.5, alpha=0.55)
    ax.plot(n, run[0], color=lm.CORAL, lw=1.2)
    ax.axhline(3.5, color=lm.INK, lw=0.8, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xlim(1, N); ax.set_ylim(1, 6)
    ax.set_xlabel("number of rolls $n$ (log scale)")
    ax.set_ylabel(r"running average $\bar X_n$")
    ax.text(1.15e3, 4.25, r"$3.5 \pm 2\sigma/\sqrt{n}$", fontsize=8, color=A)
    ax.annotate("", xy=(2.6e3, 3.5 + 2 * sigma / np.sqrt(2.6e3)), xytext=(2.0e3, 4.2),
                arrowprops=dict(arrowstyle="-|>", color=A, lw=0.7))
    lm.annotate(ax, "one run", xy=(6, run[0][5]), xytext=(1.6, 5.4), color=lm.CORAL)
    ax.text(2.5e3, 3.3, r"$\mathbb{E}[X]=3.5$", fontsize=8, va="top", ha="center")
    ax.set_title("(a) 25 independent runs", loc="left", fontsize=8.5)

    # (b) exact distribution of the mean of n rolls
    ax = axes[1]
    base = np.zeros(7); base[1:] = 1 / 6
    cols = {10: lm.PURPLE, 100: lm.BLUE, 1000: A}
    dist = np.array([1.0])
    for k in range(1, 1001):
        dist = np.convolve(dist, base)
        if k in cols:
            sums = np.arange(len(dist))
            m = sums / k
            dens = dist * k   # probability per unit of the mean
            keep = dens > 1e-4
            ax.plot(m[keep], dens[keep], color=cols[k], lw=1.4)
            ax.fill_between(m[keep], 0, dens[keep], color=cols[k], alpha=0.12, lw=0)
    ax.text(4.35, 0.75, "$n=10$", color=lm.PURPLE, fontsize=8)
    ax.text(3.95, 2.2, "$n=100$", color=lm.BLUE, fontsize=8)
    ax.text(3.66, 6.9, "$n=1000$", color=A, fontsize=8)
    ax.set_xlim(1.5, 5.5); ax.set_ylim(0, 8)
    ax.set_xlabel(r"value of $\bar X_n$")
    ax.set_ylabel("probability per unit")
    ax.set_title(r"(b) how $\bar X_n$ is distributed", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.6)
    lm.save(fig, __file__, "ch02_lln")
    print("final avgs", run[:, -1].min(), run[:, -1].max())


if __name__ == "__main__":
    fig_lln()
