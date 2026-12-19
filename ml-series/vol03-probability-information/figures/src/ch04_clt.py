"""Chapter 4: the central limit theorem.
Figure ch04_clt: exact distributions of standardized sums of n i.i.d.
variables (uniform, fair die, exponential) for n = 1, 2, 5, 30, against the
standard normal density. All curves are exact (Irwin-Hall, convolution of
the die's PMF, Gamma), not simulated."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
NS = [1, 2, 5, 30]
z = np.linspace(-3.6, 3.6, 700)
phi = stats.norm.pdf(z)


def fig_clt():
    fig, axes = plt.subplots(3, 4, figsize=(lm.WIDTHS["wide"], 3.9), sharex=True, sharey=True)
    rows = ["uniform on $(0,1)$", "fair die", "exponential"]
    cols = [lm.BLUE, lm.PURPLE, lm.CORAL]
    die = np.ones(6) / 6
    for j, n in enumerate(NS):
        # uniform: Irwin-Hall
        ax = axes[0, j]
        m, s = n / 2, np.sqrt(n / 12)
        dens = s * stats.irwinhall(n).pdf(m + z * s)
        ax.fill_between(z, 0, dens, color=cols[0], alpha=0.25, lw=0)
        ax.plot(z, dens, color=cols[0], lw=1.2)
        # die: exact pmf by convolution
        ax = axes[1, j]
        pmf = die.copy()
        for _ in range(n - 1):
            pmf = np.convolve(pmf, die)
        vals = np.arange(n, 6 * n + 1)
        m, s = 3.5 * n, np.sqrt(35 * n / 12)
        zz = (vals - m) / s
        h = pmf * s  # probability per unit of z (spacing 1/s)
        keep = np.abs(zz) <= 3.6
        ax.vlines(zz[keep], 0, h[keep], color=cols[1], lw=1.6 if n < 5 else (1.1 if n < 30 else 0.55))
        # exponential: Gamma(n, 1)
        ax = axes[2, j]
        s = np.sqrt(n)
        dens = s * stats.gamma(n).pdf(n + z * s)
        ax.fill_between(z, 0, dens, color=cols[2], alpha=0.25, lw=0)
        ax.plot(z, dens, color=cols[2], lw=1.2)
        ax.text(3.5, 0.82, f"skew {2/np.sqrt(n):.2f}", ha="right", fontsize=7.5, color="#666666")
        for i in range(3):
            axes[i, j].plot(z, phi, color="#222222", lw=0.9, ls=(0, (3, 1.6)), zorder=5)
        axes[0, j].set_title(f"$n={n}$", fontsize=9)
        axes[2, j].set_xlabel("standardized sum", fontsize=7.5, labelpad=1)
    for i in range(3):
        axes[i, 0].set_ylabel(rows[i], fontsize=8, color=cols[i])
        axes[i, 0].set_yticks([0, 0.5, 1])
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_xlim(-3.6, 3.6)
    axes[0, 0].set_xticks([-3, 0, 3])
    lm.annotate(axes[1, 3], r"$\mathcal{N}(0,1)$", xy=(1.0, stats.norm.pdf(1.0)), xytext=(1.6, 0.72), color="#222222")
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    lm.save(fig, __file__, "ch04_clt")


if __name__ == "__main__":
    fig_clt()
