"""Chapter 2: the probabilistic view.
(1) ch02_slices: the model p(y|x) = N(y | w0 + w1 x, sigma^2) drawn as sideways
    bell curves along the regression line, over synthetic data drawn from it.
(2) ch02_outliers: Gaussian vs Laplace noise (densities and negative logs), and
    least-squares vs least-absolute-deviations fits to data with two outliers.
Synthetic data throughout, seeded RNG."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from scipy.optimize import linprog

lm.setup(accent="A93226")


def fig_slices():
    rng = np.random.default_rng(11)
    w0, w1, sig = 1.0, 0.8, 0.5
    N = 45
    x = rng.uniform(0.2, 5.3, N)
    y = w0 + w1 * x + rng.normal(0, sig, N)
    fig, ax = lm.figure("text", aspect=0.52)
    xx = np.linspace(0, 5.6, 10)
    ax.plot(xx, w0 + w1 * xx, color=lm.ACCENT, lw=1.6, zorder=3)
    ax.scatter(x, y, s=10, color=lm.BLUE, alpha=0.75, zorder=4, lw=0)
    scale = 0.75  # horizontal size of the bells, in x units, at the peak
    for xc in [1.0, 2.75, 4.5]:
        mu = w0 + w1 * xc
        t = np.linspace(-3.2 * sig, 3.2 * sig, 200)
        dens = np.exp(-t ** 2 / (2 * sig ** 2))
        ax.plot([xc, xc], [mu - 3.2 * sig, mu + 3.2 * sig], color="#999", lw=0.6, zorder=1)
        ax.plot(xc + scale * dens, mu + t, color=lm.ACCENT, lw=1.0, zorder=2)
        for k, a in [(2, 0.12), (1, 0.22)]:
            m = np.abs(t) <= k * sig
            ax.fill_betweenx(mu + t[m], xc, xc + scale * dens[m], color=lm.ACCENT, alpha=a, lw=0, zorder=1)
        ax.plot([xc], [mu], marker="o", ms=3.5, color=lm.ACCENT, zorder=5)
    xc = 4.5; mu = w0 + w1 * xc
    ax.annotate("", xy=(xc - 0.12, mu + sig), xytext=(xc - 0.12, mu),
                arrowprops=dict(arrowstyle="<->", color=lm.INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(xc - 0.2, mu + sig / 2, r"$\sigma$", ha="right", va="center", fontsize=9)
    lm.annotate(ax, r"$p(y\,|\,x)=\mathcal{N}(y\,|\,\mathbf{w}^{\mathsf{T}}\mathbf{x},\ \sigma^2)$",
                xy=(1.0 + scale * 0.6, w0 + w1 * 1.0 + 0.5), xytext=(0.15, 5.6), color=lm.ACCENT)
    lm.annotate(ax, r"mean $\mathbf{w}^{\mathsf{T}}\mathbf{x}$ on the line", xy=(2.75, w0 + w1 * 2.75),
                xytext=(3.15, 1.2))
    ax.set_xlim(0, 5.6); ax.set_ylim(-0.5, 6.6)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    lm.save(fig, __file__, "ch02_slices")


def lad_fit(X, y):
    """Least absolute deviations by linear programming: min sum t, -t <= y - Xw <= t."""
    N, D = X.shape
    c = np.r_[np.zeros(D), np.ones(N)]
    A = np.block([[X, -np.eye(N)], [-X, -np.eye(N)]])
    b = np.r_[y, -y]
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * D + [(0, None)] * N)
    return res.x[:D]


def fig_outliers():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    r = np.linspace(-4, 4, 400)
    s = 1.0; bL = 1.0   # unit Gaussian sd and unit Laplace scale, so -log p = r^2/2 and |r| (+ const)
    g = np.exp(-r ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)
    L = np.exp(-np.abs(r) / bL) / (2 * bL)
    ax = axs[0]
    ax.plot(r, g, color=lm.ACCENT); ax.plot(r, L, color=lm.BLUE)
    ax.text(0.75, 0.38, "Gaussian", color=lm.ACCENT, fontsize=8)
    ax.text(-3.9, 0.45, "Laplace", color=lm.BLUE, fontsize=8)
    lm.annotate(ax, "heavier\ntails", xy=(3.0, 0.03), xytext=(2.3, 0.2), color=lm.BLUE)
    ax.set_title("(a) noise density $p(r)$", loc="left", fontsize=9)
    ax.set_xlabel("residual $r$"); ax.set_ylim(0, 0.56); ax.set_yticks([0, 0.25, 0.5])
    ax = axs[1]
    ax.plot(r, r ** 2 / 2, color=lm.ACCENT); ax.plot(r, np.abs(r), color=lm.BLUE)
    ax.text(1.0, 4.6, r"$\frac{1}{2}r^2$", color=lm.ACCENT, fontsize=9)
    ax.text(2.6, 1.6, r"$|r|$", color=lm.BLUE, fontsize=9)
    ax.set_ylim(0, 6); ax.set_xlabel("residual $r$")
    ax.set_title(r"(b) loss $=-\log p(r)$ + const", loc="left", fontsize=9)
    # (c) fits
    rng = np.random.default_rng(5)
    N = 18
    x = np.sort(rng.uniform(0, 10, N))
    y = 1 + 0.5 * x + rng.normal(0, 0.4, N)
    idx = [N - 3, N - 1]
    y[idx] = y[idx] - np.array([5.0, 6.5])     # two corrupted readings
    X = np.c_[np.ones(N), x]
    w2 = np.linalg.lstsq(X, y, rcond=None)[0]
    w1 = lad_fit(X, y)
    print("LS", w2.round(3), "LAD", w1.round(3))
    ax = axs[2]
    xx = np.linspace(-0.3, 10.3, 10)
    ax.plot(xx, w2[0] + w2[1] * xx, color=lm.ACCENT, lw=1.6)
    ax.plot(xx, w1[0] + w1[1] * xx, color=lm.BLUE, lw=1.6)
    ok = np.ones(N, bool); ok[idx] = False
    ax.scatter(x[ok], y[ok], s=14, color=lm.INK, zorder=5, lw=0)
    ax.scatter(x[idx], y[idx], s=26, facecolor="white", edgecolor=lm.INK, lw=1.0, zorder=5)
    ax.text(10.4, w2[0] + w2[1] * 10.3 - 0.1, "squared\n(Gaussian)", color=lm.ACCENT, fontsize=7.5, va="center")
    ax.text(10.4, w1[0] + w1[1] * 10.3, "absolute\n(Laplace)", color=lm.BLUE, fontsize=7.5, va="center")
    lm.annotate(ax, "two outliers", xy=(x[idx[0]] - 0.15, y[idx[0]] - 0.2), xytext=(3.2, -0.6))
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-1.5, 7.2)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title("(c) the fitted lines", loc="left", fontsize=9)
    fig.tight_layout(w_pad=0.9)
    lm.save(fig, __file__, "ch02_outliers")


if __name__ == "__main__":
    fig_slices()
    fig_outliers()
