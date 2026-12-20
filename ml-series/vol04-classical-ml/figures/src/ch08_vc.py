"""Chapter 8: shattering and the VC bound.
ch08_shatter: lines in the plane shatter three points (all 8 labellings, each
  with a computed max-margin separating line) but no four points.
ch08_growth: (a) growth function of half-planes vs 2^N and Sauer's bound;
  (b) the VC bound for thresholds vs the actual worst-case gap measured by
  simulation in the two-Gaussian world of Chapter 1 (seeded)."""
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from math import comb, log, sqrt, e
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="A93226")


def best_line(P, y):
    """Max-margin separating direction by scanning angles; None if impossible."""
    best = None
    for th in np.linspace(0, 2 * np.pi, 3600, endpoint=False):
        u = np.array([np.cos(th), np.sin(th)])
        s = P @ u
        if y.all():
            gap, c = 0.9, s.min() - 0.3
        elif (~y).all():
            gap, c = 0.9, s.max() + 0.3
        else:
            lo, hi = s[~y].max(), s[y].min()
            gap, c = hi - lo, (hi + lo) / 2
        if gap > 0 and (best is None or gap > best[0]):
            best = (gap, u, c)
    return best


def draw_panel(ax, P, y, title, possible=True):
    g = np.linspace(-0.6, 1.6, 300)
    X, Y = np.meshgrid(g, g)
    if possible:
        _, u, c = best_line(P, y)
        side = (X * u[0] + Y * u[1] > c)
        ax.contourf(X, Y, side.astype(float), levels=[-0.5, 0.5, 1.5],
                    colors=[lm.BLUE, lm.ACCENT], alpha=0.13)
        ax.contour(X, Y, X * u[0] + Y * u[1] - c, levels=[0], colors=[lm.INK], linewidths=1.0)
    else:
        ax.add_patch(plt.Rectangle((-0.6, -0.6), 2.2, 2.2, color="#F2F2F2", zorder=0))
        ax.text(0.5, -0.47, "no line works", ha="center", fontsize=7.5, color=lm.WARN)
    ax.scatter(P[y, 0], P[y, 1], s=34, color=lm.ACCENT, zorder=5, edgecolor="white", lw=0.6)
    ax.scatter(P[~y, 0], P[~y, 1], s=30, facecolor="white", edgecolor=lm.BLUE, lw=1.3, zorder=5)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=7.8, pad=2.5)


def fig_shatter():
    P3 = np.array([[0.0, 0.1], [1.0, 0.0], [0.45, 1.0]])
    fig, axs = plt.subplots(2, 5, figsize=(lm.WIDTHS["wide"], 2.85),
                            gridspec_kw=dict(wspace=0.08, hspace=0.28))
    labs = list(itertools.product([0, 1], repeat=3))
    for i, lab in enumerate(labs):
        ax = axs.flat[i]
        y = np.array(lab, bool)
        draw_panel(ax, P3, y, "labelling %d of 8" % (i + 1))
    P4 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    draw_panel(axs.flat[8], P4, np.array([1, 0, 1, 0], bool), "4 points, corners", possible=False)
    P4b = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.5, 0.38]])
    draw_panel(axs.flat[9], P4b, np.array([0, 0, 0, 1], bool), "4 points, one inside", possible=False)
    # sanity: verify impossibility claims by scanning
    assert best_line(P4, np.array([1, 0, 1, 0], bool)) is None
    assert best_line(P4b, np.array([0, 0, 0, 1], bool)) is None
    lm.save(fig, __file__, "ch08_shatter")


def sup_gap(N, rng, ts):
    y = rng.integers(0, 2, N); x = rng.normal(2 * y - 1, 1)
    # empirical risk is a step function; evaluate on a fine grid plus just left/right of data
    cand = np.concatenate([ts, x - 1e-9, x + 1e-9])
    xs = np.sort(x); ys = y[np.argsort(x)]
    # errors for threshold t: class-1 points with x<=t  +  class-0 points with x>t
    c1_left = np.concatenate([[0], np.cumsum(ys == 1)])
    c0_right = np.concatenate([[0], np.cumsum((ys == 0)[::-1])])[::-1]
    idx = np.searchsorted(xs, cand, side="right")
    emp = (c1_left[idx] + c0_right[idx]) / N
    Rt = 0.5 * (1 - norm.cdf(cand + 1)) + 0.5 * norm.cdf(cand - 1)
    return np.abs(emp - Rt).max()


def fig_growth():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                            gridspec_kw=dict(wspace=0.34))
    ax = axs[0]
    Ns = np.arange(1, 31)
    two = 2.0 ** Ns
    half = Ns ** 2 - Ns + 2                       # half-planes, points in general position
    sauer = np.array([sum(comb(int(n), i) for i in range(4)) for n in Ns])
    ax.plot(Ns, two, color=lm.GRAY, lw=1.6)
    ax.plot(Ns, sauer, color=lm.PURPLE, lw=1.4, ls=(0, (4, 2)))
    ax.plot(Ns, half, color=lm.ACCENT, lw=1.8)
    ax.axvline(3, color=lm.INK, lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.text(17.2, 2.0e5, "$2^N$: every labelling", color=lm.GRAY, fontsize=7.8, ha="right")
    ax.text(29.5, 1.6e4, "Sauer's bound: $\\sum_{i\\leq 3}\\binom{N}{i}$", color=lm.PURPLE, fontsize=7.8, ha="right")
    ax.text(29.5, 70, "lines: $N^2-N+2$", color=lm.ACCENT, fontsize=7.8, ha="right")
    ax.text(3.4, 3e7, "$d_{\\mathrm{VC}}=3$", fontsize=7.5, color=lm.INK)
    ax.set_xlabel("number of points $N$")
    ax.set_ylabel("labellings achievable")
    ax.set_xlim(1, 30); ax.set_ylim(1, 2e9)
    ax.set_yticks([1, 1e3, 1e6, 1e9]); ax.set_yticklabels(["1", "$10^3$", "$10^6$", "$10^9$"])
    ax.set_title("(a) growth function of lines in the plane", fontsize=8.5, loc="left")

    ax = axs[1]
    rng = np.random.default_rng(8)
    ts = np.linspace(-6, 6, 2001)
    Ngrid = np.unique(np.round(np.geomspace(20, 20000, 14)).astype(int))
    reps = 400
    q95 = []
    for N in Ngrid:
        gaps = [sup_gap(N, rng, ts) for _ in range(reps)]
        q95.append(np.quantile(gaps, 0.95))
    q95 = np.array(q95)
    Nf = np.geomspace(20, 20000, 200)
    vc = np.sqrt((1 * (np.log(2 * Nf) + 1) + np.log(4 / 0.05)) / Nf)
    one = np.sqrt(np.log(2 / 0.05) / (2 * Nf))
    print("q95 gap", dict(zip(Ngrid, np.round(q95, 4))))
    print("VC bound at N=1000", np.sqrt((np.log(2000) + 1 + np.log(80)) / 1000))
    ax.plot(Nf, vc, color=lm.GREEN, lw=1.8)
    ax.plot(Nf, one, color=lm.GRAY, lw=1.2, ls=(0, (1, 1.5)))
    ax.plot(Ngrid, q95, "o-", color=lm.ACCENT, ms=3.2, lw=1.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.text(60, 0.6, "VC bound ($d_{\\mathrm{VC}}=1$)", color=lm.GREEN, fontsize=7.8, ha="left")
    lm.annotate(ax, "Hoeffding for one\nfixed threshold (dotted)", (4000, np.sqrt(np.log(40) / 8000)),
                (1500, 0.16), color="#666666")
    lm.annotate(ax, "actual worst gap over\nall thresholds (95% of\nsimulated training sets)",
                (Ngrid[4], q95[4]), (24, 0.0065), color=lm.ACCENT)
    ax.set_xlabel("number of examples $N$")
    ax.set_ylabel("$\\sup_t |\\hat R_N(h_t) - R(h_t)|$")
    ax.set_ylim(0.004, 0.9)
    ax.set_title("(b) the bound has the right slope, not the right size", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_growth")


if __name__ == "__main__":
    fig_shatter()
    fig_growth()
