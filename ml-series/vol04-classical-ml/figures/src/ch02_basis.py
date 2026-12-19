"""Chapter 2: basis functions.
(1) ch02_basis_families: polynomial, Gaussian-bump and sigmoid basis functions.
(2) ch02_bumps: a least-squares fit with 9 Gaussian bumps (width 0.08), showing
    each weighted bump and their sum.
(3) ch02_poly: least-squares polynomial fits of degree 1, 3 and 9 to 10 points.
Synthetic data: y = sin(2 pi x) + Gaussian noise (sd 0.2), seeded RNG."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="A93226")
rng = np.random.default_rng(7)
f_true = lambda x: np.sin(2 * np.pi * x)
xx = np.linspace(0, 1, 400)


def gauss_basis(x, centres, s):
    return np.exp(-(x[:, None] - centres[None, :]) ** 2 / (2 * s ** 2))


def fig_families():
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.95), sharey=False)
    cols = [lm.ACCENT, lm.BLUE, lm.GREEN, lm.PURPLE, lm.GOLD]
    u = np.linspace(-1, 1, 400)
    ax = axs[0]
    for j in range(5):
        ax.plot(u, u ** j, color=cols[j], lw=1.5)
    for j, (xt, yt) in enumerate([(0.0, 1.08), (-0.42, -0.66), (-0.72, 0.66), (-0.84, -0.40), (0.62, -0.22)]):
        ax.text(xt, yt, f"$x^{j}$" if j > 1 else ("$1$" if j == 0 else "$x$"), color=cols[j], fontsize=8.5,
                ha="center")
    ax.set_ylim(-1.15, 1.25); ax.set_title(r"(a) polynomials $\phi_j(x)=x^j$", loc="left", fontsize=9)
    ax = axs[1]
    for k, c in enumerate(np.linspace(-1, 1, 5)):
        ax.plot(u, np.exp(-(u - c) ** 2 / (2 * 0.22 ** 2)), color=cols[k], lw=1.5)
    ax.set_ylim(-0.05, 1.18); ax.set_title(r"(b) Gaussian bumps", loc="left", fontsize=9)
    lm.annotate(ax, r"centre $\mu_j$", xy=(0.0, 1.0), xytext=(0.2, 1.1))
    ax = axs[2]
    for k, c in enumerate(np.linspace(-1, 1, 5)):
        ax.plot(u, 1 / (1 + np.exp(-(u - c) / 0.12)), color=cols[k], lw=1.5)
    ax.set_ylim(-0.05, 1.18); ax.set_title(r"(c) sigmoids", loc="left", fontsize=9)
    for ax in axs:
        ax.set_xlim(-1.05, 1.05); ax.set_xticks([-1, 0, 1]); ax.set_xlabel("$x$")
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch02_basis_families")


def fig_bumps():
    N = 25
    x = np.sort(rng.uniform(0, 1, N))
    y = f_true(x) + rng.normal(0, 0.2, N)
    centres = np.linspace(0, 1, 9)
    s = 0.08
    Phi = gauss_basis(x, centres, s)
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    print("bump weights", w.round(2))
    Pxx = gauss_basis(xx, centres, s)
    fig, ax = lm.figure("text", aspect=0.50)
    for j in range(9):
        comp = w[j] * Pxx[:, j]
        col = lm.BLUE if w[j] > 0 else lm.PURPLE
        ax.fill_between(xx, 0, comp, color=col, alpha=0.10, lw=0)
        ax.plot(xx, comp, color=col, lw=0.9, alpha=0.8)
    ax.plot(xx, Pxx @ w, color=lm.ACCENT, lw=2.0, zorder=4)
    ax.scatter(x, y, s=16, color=lm.INK, zorder=5, edgecolor="white", lw=0.5)
    ax.axhline(0, color="#999", lw=0.5, zorder=0)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-1.75, 1.6)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    j = 6
    lm.annotate(ax, r"one weighted bump $w_j\phi_j(x)$" + "\n" + r"(here $w_j<0$)", xy=(centres[j] + 0.03, w[j] * np.exp(-0.03**2/(2*s*s))),
                xytext=(0.28, -1.62), color=lm.PURPLE)
    lm.annotate(ax, r"$w_j\phi_j(x)$, $w_j>0$", xy=(centres[1] - 0.04, w[1] * np.exp(-0.04**2/(2*s*s))),
                xytext=(0.0, 1.35), color=lm.BLUE)
    lm.annotate(ax, r"sum $\hat y(x)=\sum_j w_j\phi_j(x)$", xy=(0.66, (Pxx @ w)[int(0.66 * 399)]),
                xytext=(0.55, 0.95), color=lm.ACCENT)
    lm.save(fig, __file__, "ch02_bumps")


def fig_poly():
    rng2 = np.random.default_rng(3)
    N = 10
    x = np.linspace(0.03, 0.97, N) + rng2.uniform(-0.03, 0.03, N)
    y = f_true(x) + rng2.normal(0, 0.2, N)
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.0), sharey=True)
    for ax, M, lab in zip(axs, [1, 3, 9], ["(a) degree 1", "(b) degree 3", "(c) degree 9"]):
        # scale-safe: fit in a centred variable
        u, uu = 2 * x - 1, 2 * xx - 1
        V = np.vander(u, M + 1, increasing=True)
        w, *_ = np.linalg.lstsq(V, y, rcond=None)
        fit = np.vander(uu, M + 1, increasing=True) @ w
        sse = ((V @ w - y) ** 2).sum()
        print("degree", M, "train SSE", round(sse, 4))
        ax.plot(xx, f_true(xx), color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
        ax.plot(xx, fit, color=lm.ACCENT, lw=1.8)
        ax.scatter(x, y, s=16, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.5)
        ax.set_ylim(-1.7, 1.7); ax.set_xlim(-0.02, 1.02)
        ax.set_title(lab, loc="left", fontsize=9)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("$x$")
        ax.text(0.98, 1.50, f"training SSE {sse:.2f}" if sse > 1e-3 else "training SSE 0.00",
                fontsize=7.5, ha="right", color="#555")
    axs[0].set_ylabel("$y$")
    axs[0].text(0.03, -1.4, r"dashed: true $\sin 2\pi x$", fontsize=7.5, color="#777")
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch02_poly")


if __name__ == "__main__":
    fig_families()
    fig_bumps()
    fig_poly()
