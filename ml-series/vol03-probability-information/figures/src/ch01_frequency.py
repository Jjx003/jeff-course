"""Chapter 1: the frequentist reading of probability.
 - ch01_frequency: running fraction of heads in five simulated sequences of fair-coin
   flips (seeded), settling towards 1/2; faint band = 1/2 +- 0.5/sqrt(n), the typical
   size of the wobble (made precise in Chapter 2).
 - ch01_streaks: the gambler's fallacy. In ten million simulated flips, the fraction
   of heads immediately after a run of k heads, for k = 0..8."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1E8449")


def fig_frequency():
    rng = np.random.default_rng(2024)
    n_max = 10_000
    n = np.arange(1, n_max + 1)
    fig, ax = lm.figure("text", aspect=0.52)
    band = 0.5 / np.sqrt(n)
    ax.fill_between(n, 0.5 - band, 0.5 + band, color=lm.ACCENT, alpha=0.09, lw=0)
    cols = [lm.ACCENT, lm.CORAL, lm.BLUE, lm.PURPLE, lm.GOLD]
    for k, col in enumerate(cols):
        flips = rng.integers(0, 2, n_max)
        run = np.cumsum(flips) / n
        ax.plot(n, run, color=col, lw=1.0, alpha=0.9)
        print(f"seq {k}: after 10 {run[9]:.2f}, 100 {run[99]:.3f}, 1000 {run[999]:.4f}, "
              f"10000 {run[-1]:.4f}")
    ax.axhline(0.5, color=lm.INK, lw=0.6, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xlim(1, n_max); ax.set_ylim(0, 1)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("number of flips $n$ (log scale)")
    ax.set_ylabel("fraction of heads so far")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    lm.annotate(ax, "early on: anything goes", xy=(3, 0.67), xytext=(4.5, 0.9))
    lm.annotate(ax, r"typical wobble $\approx 0.5/\sqrt{n}$", xy=(600, 0.5 + 0.5 / np.sqrt(600)),
                xytext=(250, 0.8), color=lm.ACCENT)
    ax.text(9000, 0.45, "settles near $1/2$", ha="right", va="top", fontsize=8, color=lm.INK)
    lm.save(fig, __file__, "ch01_frequency")


def fig_streaks():
    rng = np.random.default_rng(1654)
    M = 10_000_000
    flips = rng.integers(0, 2, M).astype(np.int8)
    # length of the current run of heads ending at each position
    # vectorised run-length: the run of heads ending at i starts after the last tail
    idx = np.arange(M)
    last_tail = np.where(flips == 0, idx, -1)
    last_tail = np.maximum.accumulate(last_tail)
    run = idx - last_tail          # number of consecutive heads ending at position i
    prev_run = run[:-1]
    nxt = flips[1:]
    ks = np.arange(0, 9)
    frac, counts = [], []
    for k in ks:
        sel = prev_run >= k
        frac.append(nxt[sel].mean()); counts.append(sel.sum())
    frac, counts = np.array(frac), np.array(counts)
    se = np.sqrt(frac * (1 - frac) / counts)
    for k, f, c in zip(ks, frac, counts):
        print(f"after >= {k} heads in a row: next heads {f:.4f}  (n = {c})")
    fig, ax = lm.figure("text", aspect=0.45)
    ax.axhline(0.5, color=lm.INK, lw=0.6, ls=(0, (3, 2)))
    ax.errorbar(ks, frac, yerr=2 * se, fmt="o", color=lm.ACCENT, ms=4.5, capsize=2.5,
                lw=1.0, mfc="white", mew=1.3)
    for k, c in zip(ks, counts):
        ax.text(k, 0.433, f"{c/1e6:.1f}M" if c >= 1e6 else f"{c/1e3:.0f}k", ha="center", fontsize=6.8, color=lm.GRAY)
    ax.set_ylim(0.42, 0.58); ax.set_xlim(-0.5, 8.5)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("length of the run of heads just seen ($k$ or more)")
    ax.set_ylabel("fraction of heads\non the next flip")
    ax.set_yticks([0.45, 0.5, 0.55])
    ax.text(4, 0.556, "if tails were \u201cdue\u201d after a run of heads,\n"
            "the dots would drift below the dashed line", ha="center", va="center",
            fontsize=7.8, color=lm.CORAL, linespacing=1.3)
    ax.text(8.45, 0.443, "(grey: number of such runs)", ha="right", fontsize=6.8, color=lm.GRAY)
    lm.save(fig, __file__, "ch01_streaks")


if __name__ == "__main__":
    fig_frequency()
    fig_streaks()
