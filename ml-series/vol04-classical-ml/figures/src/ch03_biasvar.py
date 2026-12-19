"""Chapter 3, Section 2: bias and variance.
(1) ch03_darts: the dartboard picture of bias and variance (simulated throws).
(2) ch03_universes: polynomial fits of degree 1, 3, 9 to 20 independent
    training sets, with the exact average fit over all training sets.
(3) ch03_decomp: squared bias, variance and noise versus degree, computed
    exactly (the least-squares fit is linear in the targets).
Training sets: the ten input locations of Chapter 2's Figure ch02-poly are kept
fixed; each training set redraws the noise (y = sin 2 pi x + N(0, 0.2^2)).
Bias^2 and variance are averaged over x uniform on [0, 1]."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

lm.setup(accent="A93226")
SIG = 0.2
f_true = lambda x: np.sin(2 * np.pi * x)
xx = np.linspace(0, 1, 1001)


def ch02_inputs():
    rng2 = np.random.default_rng(3)
    N = 10
    return np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)


def vander(x, M):
    return np.vander(2 * x - 1, M + 1, increasing=True)


def simulate(M, T=5000, seed=0):
    """Fits of degree M to T training sets; returns predictions on xx."""
    x = ch02_inputs()
    V = vander(x, M)
    pinv = np.linalg.pinv(V)                         # least squares operator
    rng = np.random.default_rng(seed)
    Y = f_true(x)[None, :] + rng.normal(0, SIG, (T, x.size))
    W = Y @ pinv.T                                   # (T, M+1)
    return W @ vander(xx, M).T, x, Y


def exact(M):
    """Exact squared bias and variance (averaged over x in [0,1]).
    The fit is linear in y: prediction(xx) = A y with A = V(xx) pinv(V(x))."""
    x = ch02_inputs()
    A = vander(xx, M) @ np.linalg.pinv(vander(x, M))
    fbar = A @ f_true(x)                             # E[prediction]
    var = SIG ** 2 * (A ** 2).sum(1)                 # Var[prediction] at each xx
    return np.mean((fbar - f_true(xx)) ** 2), np.mean(var), fbar


def fig_darts():
    rng = np.random.default_rng(5)
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95))
    cases = [(0.0, 0.0, 0.16, "(a) low bias,\nlow variance"),
             (0.0, 0.0, 0.40, "(b) low bias,\nhigh variance"),
             (0.45, 0.28, 0.12, "(c) high bias,\nlow variance"),
             (0.45, 0.28, 0.36, "(d) high bias,\nhigh variance")]
    for ax, (mx, my, sd, lab) in zip(axs, cases):
        for r, c in zip([1.0, 0.75, 0.5, 0.25], ["#F4EDEC", "#ECDCDA", "#E2C9C6", "#D7B3AF"]):
            ax.add_patch(Circle((0, 0), r, fc=c, ec="white", lw=1.0))
        ax.add_patch(Circle((0, 0), 0.07, fc=lm.ACCENT, ec="none"))
        pts = rng.normal(0, 1, (14, 2))
        pts = (pts - pts.mean(0)) / pts.std(0) * sd + [mx, my]   # schematic: exact mean and spread
        ax.scatter(pts[:, 0], pts[:, 1], s=11, color=lm.INK, zorder=4, edgecolor="white", lw=0.4)
        m = pts.mean(0)
        ax.plot(*m, marker="+", ms=11, mew=1.8, color=lm.GOLD, zorder=5)
        ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(lab, fontsize=8.5, loc="center")
    fig.text(0.5, -0.02, "bullseye = the truth $f(x)$     dots = fits from different training sets     "
             "gold cross = their average $\\bar f(x)$", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout(w_pad=0.2)
    lm.save(fig, __file__, "ch03_darts")


def fig_universes():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.15), sharey=True)
    for ax, M, lab in zip(axs, [1, 3, 9], ["(a) degree 1", "(b) degree 3", "(c) degree 9"]):
        P, x, Y = simulate(M)
        b2, var, fbar = exact(M)
        print(f"degree {M}: bias^2 {b2:.4f}  variance {var:.4f}")
        for t in range(20):
            ax.plot(xx, P[t], color=lm.ACCENT, lw=0.6, alpha=0.35)
        ax.plot(xx, f_true(xx), color=lm.INK, lw=1.1, ls=(0, (4, 2)))
        ax.plot(xx, fbar, color=lm.GOLD, lw=2.0)
        ax.set_ylim(-1.75, 1.75); ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("$x$")
        ax.set_title(lab, loc="left", fontsize=9)
        ax.text(0.97, -1.62, f"bias$^2$ {b2:.3f}\nvariance {var:.3f}" if var < 1 else
                f"bias$^2$ {b2:.3f}\nvariance {var:.2f}", fontsize=7.2, ha="right", color="#444",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    axs[0].set_ylabel("$y$")
    lm.annotate(axs[0], r"average fit $\bar f$", xy=(0.80, -0.27), xytext=(0.42, 1.25), color="#9A6E0E")
    lm.annotate(axs[0], r"truth $f$", xy=(0.24, 0.99), xytext=(0.03, 1.48), color=lm.INK)
    lm.annotate(axs[2], "20 fits,\n20 training sets", xy=(0.93, 1.3), xytext=(0.36, 1.25), color=lm.ACCENT)
    fig.tight_layout(w_pad=0.5)
    lm.save(fig, __file__, "ch03_universes")


def fig_decomp():
    degs = np.arange(10)
    B2, VAR = [], []
    for M in degs:
        b2, var, _ = exact(M)
        B2.append(b2); VAR.append(var)
    B2, VAR = np.array(B2), np.array(VAR)
    TOT = B2 + VAR + SIG ** 2
    for M in degs:
        print(f"degree {M}: bias^2 {B2[M]:.4f} var {VAR[M]:.4f} total {TOT[M]:.4f}")
    fig, ax = lm.figure("text", aspect=0.6)
    ax.plot(degs, TOT, "-o", color=lm.INK, ms=4, mec="white", mew=0.6, zorder=5, lw=2.0)
    ax.plot(degs, np.maximum(B2, 1e-9), "-o", color=lm.BLUE, ms=3.5, mec="white", mew=0.5)
    ax.plot(degs, VAR, "-o", color=lm.CORAL, ms=3.5, mec="white", mew=0.5)
    ax.axhline(SIG ** 2, color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
    ax.set_yscale("log"); ax.set_ylim(1.5e-3, 5)
    ax.set_xlim(-0.3, 9.3)
    ax.set_xticks(degs)
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("expected squared error")
    best = int(np.argmin(TOT))
    ax.text(0.2, 0.75, "expected test error", fontsize=8.5, color=lm.INK)
    ax.text(5.15, 0.0028, r"bias$^2$ (falls off the bottom)", fontsize=8, color=lm.BLUE)
    ax.text(4.1, 0.0118, "variance", fontsize=8.5, color=lm.CORAL, rotation=12)
    ax.text(0.2, SIG ** 2 * 1.12, r"noise $\sigma^2$", fontsize=8, color="#666", va="bottom")
    lm.annotate(ax, f"best: degree {best}", xy=(best, TOT[best]), xytext=(4.6, 0.30))
    fig.tight_layout()
    lm.save(fig, __file__, "ch03_decomp")


if __name__ == "__main__":
    fig_darts()
    fig_universes()
    fig_decomp()
