"""Chapter 3, Section 1: overfitting, seen up close.
(1) ch03_overfit_curve: training and test error of least-squares polynomials
    of degree 0..9 on the ten points of Chapter 2 (Figure ch02-poly), and the
    size of the fitted weights.
(2) ch03_moredata: a degree-9 polynomial fitted to 10, 25 and 100 points.
Synthetic data: y = sin(2 pi x) + Gaussian noise (sd 0.2), seeded RNG.
Test error = exact average squared error over x uniform on [0,1] (computed on
a fine grid) plus the noise variance 0.04."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="A93226")
SIG = 0.2
f_true = lambda x: np.sin(2 * np.pi * x)
xx = np.linspace(0, 1, 20001)


def ch02_data():
    """Exactly the ten points of Chapter 2's Figure ch02-poly."""
    rng2 = np.random.default_rng(3)
    N = 10
    x = np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)
    y = f_true(x) + rng2.normal(0, SIG, N)
    return x, y


def vander(x, M):
    return np.vander(2 * x - 1, M + 1, increasing=True)   # basis in u = 2x - 1


def fit(x, y, M):
    w, *_ = np.linalg.lstsq(vander(x, M), y, rcond=None)
    return w


def fig_curve():
    x, y = ch02_data()
    degs = np.arange(10)
    tr, te, nw = [], [], []
    for M in degs:
        w = fit(x, y, M)
        tr.append(np.mean((vander(x, M) @ w - y) ** 2))
        te.append(np.mean((vander(xx, M) @ w - f_true(xx)) ** 2) + SIG ** 2)
        nw.append(np.linalg.norm(w))
    tr, te, nw = map(np.array, (tr, te, nw))
    for M in degs:
        print(f"degree {M}: train MSE {tr[M]:.4f}  test MSE {te[M]:.4f}  |w| {nw[M]:.2f}")
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                            gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axs[0]
    ax.axhline(SIG ** 2, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.text(3.2, SIG ** 2 * 0.86, r"noise level $\sigma^2 = 0.04$", fontsize=7.5, color="#666", va="top")
    ax.plot(degs, te, "-o", color=lm.CORAL, ms=4, mec="white", mew=0.6, zorder=4)
    ax.plot(degs[:9], tr[:9], "-o", color=lm.BLUE, ms=4, mec="white", mew=0.6, zorder=4)
    ax.plot([8, 9], [tr[8], 4e-6], color=lm.BLUE, lw=1.8, ls=(0, (2, 1.5)))
    ax.plot([9], [4e-6], marker="v", color=lm.BLUE, ms=5, clip_on=False, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(4e-6, 1.2)
    ax.set_xticks(degs)
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("mean squared error")
    ax.text(5.6, 0.16, "test error", color=lm.CORAL, fontsize=8.5)
    ax.text(-0.1, 0.011, "training error", color=lm.BLUE, fontsize=8.5)
    ax.text(8.1, 4.6e-6, "exactly 0\nat degree 9", color=lm.BLUE, fontsize=7, ha="right", va="bottom")
    ax.axvspan(-0.4, 2.5, color=lm.GOLD, alpha=0.08, lw=0)
    ax.axvspan(6.5, 9.4, color=lm.CORAL, alpha=0.07, lw=0)
    ax.text(1.05, 1.5e-4, "underfitting", fontsize=7.5, color="#8a6d1e", ha="center")
    ax.text(7.95, 1.5e-2, "overfitting", fontsize=7.5, color="#b0432a", ha="center")
    ax.set_xlim(-0.4, 9.4)
    ax.set_title("(a) error versus flexibility", loc="left", fontsize=9)
    ax = axs[1]
    ax.bar(degs, nw, color=[lm.ACCENT if M == 9 else lm.GRAY for M in degs], width=0.65, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(degs)
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel(r"size of weights $\Vert\hat{\mathbf{w}}\Vert$")
    ax.text(9, nw[9] * 1.25, f"{nw[9]:.0f}", ha="center", fontsize=7.5, color=lm.ACCENT)
    ax.text(3, nw[3] * 1.25, f"{nw[3]:.1f}", ha="center", fontsize=7.5, color="#555")
    ax.text(1, nw[1] * 1.25, f"{nw[1]:.2f}", ha="center", fontsize=7.5, color="#555")
    ax.set_ylim(0.03, 200)
    ax.set_title("(b) the weights blow up", loc="left", fontsize=9)
    fig.tight_layout(w_pad=1.6)
    lm.save(fig, __file__, "ch03_overfit_curve")


def fig_moredata():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.0), sharey=True)
    rng = np.random.default_rng(12)
    x10, y10 = ch02_data()
    sets = [(x10, y10)]
    for N in (25, 100):
        x = np.sort(rng.uniform(0, 1, N))
        sets.append((x, f_true(x) + rng.normal(0, SIG, N)))
    for ax, (x, y), lab in zip(axs, sets, ["(a)", "(b)", "(c)"]):
        w = fit(x, y, 9)
        te = np.mean((vander(xx, 9) @ w - f_true(xx)) ** 2) + SIG ** 2
        print(f"N={len(x)} degree 9 test MSE {te:.4f}")
        ax.plot(xx, f_true(xx), color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
        ax.plot(xx, vander(xx, 9) @ w, color=lm.ACCENT, lw=1.8)
        ax.scatter(x, y, s=14 if len(x) < 50 else 7, color=lm.BLUE, zorder=5,
                   edgecolor="white", lw=0.4)
        ax.set_ylim(-1.7, 1.7); ax.set_xlim(-0.02, 1.02)
        ax.set_title(f"{lab} $N = {len(x)}$", loc="left", fontsize=9)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("$x$")
        ax.text(0.98, 1.45, f"test MSE {te:.3f}", fontsize=7.5, ha="right", color="#555")
    axs[0].set_ylabel("$y$")
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch03_moredata")


if __name__ == "__main__":
    fig_curve()
    fig_moredata()
