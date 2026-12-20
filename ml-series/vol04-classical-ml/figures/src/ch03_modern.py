"""Chapter 3, Section 7: double descent.
ch03_double_descent: polynomial regression on Chapter 2's ten points, carried
past degree 9 by taking the *minimum-norm* least-squares fit when there are
more weights than points. Basis: Legendre polynomials P_j(u), u = 2x - 1,
scaled by 1/(j+1) (a mild preference for low degrees when 'norm' is measured).
Up to degree 9 the basis is irrelevant (the least-squares fit is unique and
equals Figure ch03-overfit-curve's); beyond it, the scaling decides which of
the many interpolants counts as smallest.
(a) expected test error (exact: fixed inputs, noise redrawn; the fit is linear
    in y) and the test error of the one dataset of Chapter 2, versus the
    number of weights p = degree + 1;
(b)-(d) the fits on Chapter 2's ten points for p = 4, 10, 200."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from numpy.polynomial import legendre as leg
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="A93226")
SIG = 0.2
f_true = lambda x: np.sin(2 * np.pi * x)
xg = np.linspace(0, 1, 20001)


def ch02_data():
    rng2 = np.random.default_rng(3)
    N = 10
    x = np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)
    return x, f_true(x) + rng2.normal(0, SIG, N)


def basis(x, p):
    return leg.legvander(2 * x - 1, p - 1) / (np.arange(p) + 1.0)


def smoother(x, p, xe):
    """Matrix A with prediction(xe) = A y for the min-norm least-squares fit."""
    return basis(xe, p) @ np.linalg.pinv(basis(x, p), rcond=1e-12)


def main():
    x, y = ch02_data()
    N = x.size
    ps = np.unique(np.r_[np.arange(1, 31), np.round(np.logspace(np.log10(31), 3, 40)).astype(int)])
    EXP, ONE, TR = [], [], []
    for p in ps:
        A = smoother(x, p, xg)
        b2 = np.mean((A @ f_true(x) - f_true(xg)) ** 2)
        var = SIG ** 2 * np.mean((A ** 2).sum(1))
        EXP.append(b2 + var + SIG ** 2)
        ONE.append(np.mean((A @ y - f_true(xg)) ** 2) + SIG ** 2)
        TR.append(np.mean((smoother(x, p, x) @ y - y) ** 2))
    EXP, ONE, TR = map(np.array, (EXP, ONE, TR))
    for p in (1, 2, 4, 6, 8, 9, 10, 11, 12, 15, 20, 30, 50, 100, 200, 1000):
        i = int(np.where(ps == p)[0][0]) if p in ps else None
        if i is not None:
            print(f"p = {p:4d}: expected test {EXP[i]:.4f}   our dataset {ONE[i]:.4f}   train {TR[i]:.2e}")
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.95))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.62, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(0.8, N, color=lm.GOLD, alpha=0.07, lw=0)
    ax.axvspan(N, 1300, color=lm.BLUE, alpha=0.06, lw=0)
    ax.axvline(N, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.axhline(SIG ** 2, color=lm.GRAY, lw=0.8, ls=(0, (1, 2)))
    ax.plot(ps, ONE, color=lm.ACCENT, lw=1.0, alpha=0.55)
    ax.plot(ps, EXP, color=lm.INK, lw=2.0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.8, 1300); ax.set_ylim(0.02, 5)
    ax.set_xlabel("number of weights $p$ (= polynomial degree + 1)")
    ax.set_ylabel("test error")
    ax.text(1.0, 3.2, "classical regime: $p < N$\n(least squares, unique fit)", fontsize=7.8, color="#8a6d1e", va="top")
    ax.text(1150, 3.2, "modern regime: $p > N$\n(smallest-norm interpolant)", fontsize=7.8, color="#2a6585", va="top", ha="right")
    ax.text(N * 1.06, 0.0225, "interpolation threshold $p = N = 10$", fontsize=7.5, color="#555", va="bottom")
    ax.text(0.9, SIG ** 2 * 0.86, r"noise $\sigma^2$", fontsize=7.5, color="#777", va="top")
    i4 = int(np.where(ps == 4)[0][0]); i10 = int(np.where(ps == 10)[0][0]); i200 = int(np.argmin(np.abs(ps - 200)))
    lm.annotate(ax, "expected test error\n(average over training sets)", xy=(ps[i10 + 3], EXP[i10 + 3]),
                xytext=(24, 0.9))
    lm.annotate(ax, "Chapter 2's ten points", xy=(ps[i10 + 22], ONE[i10 + 22]), xytext=(120, 0.16), color=lm.ACCENT)
    for i, lab in [(i4, "b"), (i10, "c"), (i200, "d")]:
        ax.plot([ps[i]], [EXP[i]], "o", ms=4.5, color=lm.INK, mec="white", mew=0.6, zorder=5)
        ax.text(ps[i] * {"b": 0.86, "c": 0.8, "d": 1.0}[lab], EXP[i] * {"b": 0.62, "c": 1.0, "d": 0.62}[lab],
                f"({lab})", fontsize=8, ha="center", va="center", color=lm.INK)
    ax.set_title("(a) test error as the model grows past the data", loc="left", fontsize=9)
    for k, (p, lab) in enumerate([(4, "(b) $p = 4$: degree 3"), (10, "(c) $p = 10$: degree 9"),
                                  (200, "(d) $p = 200$: degree 199")]):
        a = fig.add_subplot(gs[1, k])
        A = smoother(x, p, xg)
        a.plot(xg, f_true(xg), color=lm.GRAY, lw=0.9, ls=(0, (4, 2)))
        a.plot(xg, A @ y, color=lm.ACCENT, lw=1.7)
        a.scatter(x, y, s=12, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.4)
        a.set_ylim(-1.7, 1.7); a.set_xlim(-0.02, 1.02)
        a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"]); a.set_xlabel("$x$")
        if k: a.set_yticklabels([])
        else: a.set_ylabel("$y$")
        a.set_title(lab, loc="left", fontsize=8.5)
        i = int(np.argmin(np.abs(ps - p)))
        tr = "0" if TR[i] < 1e-12 else f"{TR[i]:.3f}"
        a.text(0.98, 1.42, f"train {tr}, test {ONE[i]:.3f}", fontsize=7, ha="right", color="#555")
    lm.save(fig, __file__, "ch03_double_descent")


if __name__ == "__main__":
    main()
