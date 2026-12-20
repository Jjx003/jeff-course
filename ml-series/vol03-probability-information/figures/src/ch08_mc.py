"""Chapter 8: the Monte Carlo idea.
Figures:
  ch08_pi         (a) 1000 random darts in the unit square, quarter circle;
                  (b) running estimates of pi from 20 independent runs with
                  the band pi +/- 2 sd/sqrt(N), sd = 4 sqrt(p(1-p)), p = pi/4
  ch08_dimension  error versus number of function evaluations for a grid
                  (midpoint rule) and for Monte Carlo, integrating
                  f(x) = prod_i (pi/2) sin(pi x_i) over [0,1]^d (exact value 1),
                  for d = 1, 3, 10
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def fig_pi():
    rng = np.random.default_rng(8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                                   gridspec_kw=dict(width_ratios=[1, 1.75]))
    n = 1000
    xy = rng.random((n, 2))
    inside = (xy ** 2).sum(1) <= 1
    ax1.scatter(*xy[~inside].T, s=3.5, color=lm.GRAY, alpha=0.55, lw=0)
    ax1.scatter(*xy[inside].T, s=3.5, color=A, alpha=0.85, lw=0)
    t = np.linspace(0, np.pi / 2, 200)
    ax1.plot(np.cos(t), np.sin(t), color=lm.INK, lw=1.0)
    ax1.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color=lm.INK, lw=0.7)
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
    ax1.set_xticks([0, 1]); ax1.set_yticks([0, 1])
    k = inside.sum()
    ax1.set_title(f"(a) {k} of {n} darts inside", loc="left", fontsize=8.5)
    ax1.text(0.5, -0.2, rf"$\hat\pi = 4\times{k}/{n} = {4*k/n:.3f}$",
             ha="center", transform=ax1.transAxes, fontsize=8.5)
    print("pi darts", k, 4 * k / n)

    N = 100_000
    Ns = np.arange(1, N + 1)
    for r in range(20):
        hits = ((rng.random((N, 2)) ** 2).sum(1) <= 1)
        est = 4 * np.cumsum(hits) / Ns
        hi = r == 0
        ax2.plot(Ns, est, color=A if hi else lm.GRAY, lw=1.1 if hi else 0.5,
                 alpha=1 if hi else 0.45, zorder=3 if hi else 2)
        if hi:
            print("highlight run at 1e2,1e3,1e4,1e5", est[99], est[999], est[9999], est[-1])
    c = 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4))
    band = 2 * c / np.sqrt(Ns)
    ax2.plot(Ns, np.pi + band, color=lm.CORAL, lw=1.0, ls="--")
    ax2.plot(Ns, np.pi - band, color=lm.CORAL, lw=1.0, ls="--")
    ax2.axhline(np.pi, color=lm.INK, lw=0.7)
    ax2.set_xscale("log")
    ax2.set_xlim(10, N); ax2.set_ylim(2.6, 3.7)
    ax2.set_xlabel("number of darts $N$ (log scale)")
    ax2.set_ylabel(r"running estimate $\hat\pi_N$")
    ax2.set_title("(b) twenty independent runs", loc="left", fontsize=8.5)
    ax2.text(1.15e5, np.pi, r"$\pi$", fontsize=9, va="center", clip_on=False)
    lm.annotate(ax2, r"$\pi \pm 2\times1.64/\sqrt{N}$", xy=(300, np.pi + 2 * c / np.sqrt(300)),
                xytext=(900, 3.55), color=lm.CORAL)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch08_pi")


def fig_dimension():
    fig, ax = lm.figure("text", aspect=0.66)
    cols = {1: lm.BLUE, 3: lm.PURPLE, 10: lm.CORAL}
    rng = np.random.default_rng(3)
    for d, col in cols.items():
        # grid: n points per axis, n^d evaluations in total
        nmax = {1: 10 ** 6, 3: 100, 10: 4}[d]
        ns = np.unique(np.round(np.logspace(0, np.log10(nmax), 40)).astype(int))
        M, err = [], []
        for n in ns:
            mids = (np.arange(n) + 0.5) / n
            s = np.mean(np.pi / 2 * np.sin(np.pi * mids))
            M.append(float(n) ** d); err.append(abs(s ** d - 1))
        M = np.array(M); err = np.array(err)
        ax.plot(M, err, color=col, lw=1.6, marker="o" if d == 10 else None, ms=3)
        # Monte Carlo: exact RMS error, plus a few simulated estimates
        var = (np.pi ** 2 / 8) ** d - 1
        Mm = np.logspace(0, 6, 50)
        ax.plot(Mm, np.sqrt(var / Mm), color=col, lw=1.3, ls="--")
        for m in [10, 100, 1000, 10 ** 4, 10 ** 5]:
            x = rng.random((m, d))
            est = np.prod(np.pi / 2 * np.sin(np.pi * x), axis=1).mean()
            ax.plot(m, abs(est - 1), "o", color=col, ms=3.2, mfc="white", mew=0.9)
        print("d", d, "MC sd per sample", np.sqrt(var), "grid errs", list(zip(M[-3:], err[-3:])))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 1e6); ax.set_ylim(1e-9, 300)
    ax.set_xlabel("number of function evaluations")
    ax.set_ylabel("absolute error")
    ax.text(2e4, 3e-9, "grid, $d=1$", color=lm.BLUE, fontsize=8)
    ax.text(2.5e4, 1.2e-4, "grid, $d=3$", color=lm.PURPLE, fontsize=8, va="top", ha="center")
    ax.text(30, 12, "grid, $d=10$", color=lm.CORAL, fontsize=8, va="bottom", ha="left")
    ax.text(1.6, 2e-5, "Monte Carlo\n(dashed: typical error;\ncircles: actual runs)",
            fontsize=7.6, color=lm.INK, va="top")
    lm.annotate(ax, "", xy=(40, 0.15), xytext=(6, 3e-5))
    ax.text(1.3e6, 3.4e-3, "$d=10$", color=lm.CORAL, fontsize=7.6, va="center", clip_on=False)
    ax.text(1.3e6, 1.15e-3, "$d=3$", color=lm.PURPLE, fontsize=7.6, va="center", clip_on=False)
    ax.text(1.3e6, 2.9e-4, "$d=1$", color=lm.BLUE, fontsize=7.6, va="center", clip_on=False)
    fig.tight_layout()
    lm.save(fig, __file__, "ch08_dimension")


if __name__ == "__main__":
    fig_pi()
    fig_dimension()
