"""Chapter 3: arrivals and waiting times.
Figures:
  ch03_poisson_process  (a) a simulated stream of random arrivals (rate 2 per
                        second) with counts per one-second window; (b) counts
                        per window over a long run vs Pois(2); (c) gaps between
                        arrivals vs Exp(2). Seeded simulation.
  ch03_memoryless       remaining wait given you have already waited s:
                        exponential (unchanged) vs a bus that comes every
                        10 minutes (uniform; shrinks)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(1837)
LAM = 2.0


def simulate(T):
    """Poisson process on [0, T] built the 'many tiny coin flips' way:
    split time into slivers of width dt, each holding an arrival w.p. LAM*dt."""
    dt = 1e-4
    hits = rng.random(int(T / dt)) < LAM * dt
    return (np.nonzero(hits)[0] + rng.random(hits.sum())) * dt


def fig_poisson_process():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 1], hspace=0.75, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    T = 12
    ev = simulate(T)
    for s in range(T + 1):
        ax.axvline(s, color="#DDDDDD", lw=0.6, zorder=0)
    ax.axhline(0, color="#777777", lw=0.7, zorder=1)
    ax.vlines(ev, -0.35, 0.35, color=A, lw=1.4, zorder=3)
    counts = np.histogram(ev, bins=np.arange(T + 1))[0]
    for s, c in enumerate(counts):
        ax.text(s + 0.5, 0.62, f"{c}", ha="center", va="center", fontsize=8.5,
                color=lm.CORAL, fontweight="bold")
    ax.text(-0.15, 0.62, "count:", ha="right", va="center", fontsize=7.5, color=lm.CORAL)
    # bracket a few gaps
    gaps = np.diff(ev)
    for i in [2, int(np.argmax(gaps[:len(gaps)]))]:
        a, b = ev[i], ev[i + 1]
        ax.annotate("", xy=(a, -0.55), xytext=(b, -0.55),
                    arrowprops=dict(arrowstyle="<->", color=lm.BLUE, lw=0.8,
                                    shrinkA=0, shrinkB=0))
        ax.text((a + b) / 2, -0.78, f"gap {b - a:.2f} s", ha="center", va="top",
                fontsize=7, color=lm.BLUE)
    ax.set_xlim(-0.2, T + 0.2); ax.set_ylim(-1.15, 0.85)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, T + 1, 2))
    ax.set_xlabel("time (seconds)", labelpad=1)
    ax.set_title(r"(a) twelve seconds of arrivals, rate $\lambda = 2$ per second",
                 loc="left", fontsize=8.5)

    # long run
    long = simulate(5000)
    cnt = np.histogram(long, bins=np.arange(5001))[0]
    ax = fig.add_subplot(gs[1, 0])
    k = np.arange(0, 10)
    freq = np.array([(cnt == kk).mean() for kk in k])
    ax.bar(k, freq, width=0.7, color=A, alpha=0.85, zorder=3)
    ax.plot(k, stats.poisson.pmf(k, LAM), "o", ms=3.8, color=lm.CORAL, zorder=5,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xticks(k)
    ax.set_xlabel("arrivals in a one-second window")
    ax.set_ylabel("fraction of windows")
    ax.set_ylim(0, 0.33)
    ax.text(9.4, 0.30, "bars: 5000 simulated windows", ha="right", fontsize=7, color=A)
    ax.text(9.4, 0.265, r"dots: Poisson$(2)$ PMF", ha="right", fontsize=7, color=lm.CORAL)
    ax.set_title("(b) counts are Poisson", loc="left", fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    g = np.diff(long)
    bins = np.linspace(0, 3, 31)
    ax.hist(g, bins=bins, density=True, color=lm.BLUE, alpha=0.55, zorder=3,
            edgecolor="white", lw=0.4)
    t = np.linspace(0, 3, 300)
    ax.plot(t, LAM * np.exp(-LAM * t), color=lm.CORAL, lw=1.6, zorder=4)
    ax.set_xlim(0, 3); ax.set_ylim(0, 2.1)
    ax.set_xlabel("gap between arrivals (seconds)")
    ax.set_ylabel("density")
    lm.annotate(ax, r"$\lambda e^{-\lambda t}$", xy=(0.45, LAM * np.exp(-LAM * 0.45)),
                xytext=(1.1, 1.3), color=lm.CORAL)
    ax.text(2.95, 1.9, f"histogram: {len(g)} gaps", ha="right", fontsize=7, color=lm.BLUE)
    ax.set_title("(c) gaps are exponential", loc="left", fontsize=8.5)
    lm.save(fig, __file__, "ch03_poisson_process")
    print("mean count", cnt.mean(), "var", cnt.var(), "mean gap", g.mean())


def fig_memoryless():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25))
    t = np.linspace(0, 10, 500)
    lam = 0.25
    ax = axes[0]
    styles = [(0, A, "-", 2.4), (3, lm.BLUE, (0, (5, 3)), 1.5), (6, lm.CORAL, (0, (1.5, 2)), 1.5)]
    for s, c, ls, lw in styles:
        ax.plot(t, lam * np.exp(-lam * t), color=c, ls=ls, lw=lw,
                label=f"already waited {s} min")
    ax.set_xlim(0, 10); ax.set_ylim(0, 0.3)
    ax.set_xlabel("additional wait $t$ (minutes)")
    ax.set_ylabel("density of remaining wait")
    ax.legend(loc="upper right", fontsize=7, handlelength=2.6)
    ax.text(5.0, 0.12, "all three curves are\nthe same curve", fontsize=7.5,
            color="#555555", ha="left")
    ax.set_title(r"(a) exponential arrivals, $\lambda=\frac{1}{4}$ per minute", loc="left", fontsize=8.5)

    ax = axes[1]
    for s, c, ls, lw in [(0, A, "-", 1.8), (3, lm.BLUE, "-", 1.5), (6, lm.CORAL, "-", 1.5)]:
        L = 10 - s
        ax.plot([0, 0, L, L], [0, 1 / L, 1 / L, 0], color=c, lw=lw)
        ax.fill_between([0, L], 0, 1 / L, color=c, alpha=0.08, lw=0)
        ax.text(L - 0.15, 1 / L + 0.008, f"waited {s} min", ha="right", va="bottom",
                fontsize=7, color=c)
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 0.3)
    ax.set_xlabel("additional wait $t$ (minutes)")
    ax.set_title("(b) a bus every 10 minutes, arrival time unknown", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch03_memoryless")


if __name__ == "__main__":
    fig_poisson_process()
    fig_memoryless()
