"""Chapter 2: Bayesian linear regression.
(1) ch02_bayes_strip: sequential learning of a line y = w0 + w1 x. Top row: the
    posterior over (w0, w1) after N = 0, 1, 2, 20 points; bottom row: the data
    and six lines sampled from that posterior. True w = (-0.3, 0.5), noise sd
    0.2, prior N(0, 0.5 I). Synthetic data, seeded RNG.
(2) ch02_predictive: predictive mean and +-1, +-2 sd bands for a 9-bump Gaussian
    basis model fitted to synthetic sin(2 pi x) data with a gap; and the
    predictive sd split into noise floor and parameter uncertainty."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="A93226")


def posterior(Phi, y, sig2, tau2):
    M = Phi.shape[1]
    Sinv = Phi.T @ Phi / sig2 + np.eye(M) / tau2
    S = np.linalg.inv(Sinv)
    m = S @ Phi.T @ y / sig2
    return m, S


def fig_strip():
    rng = np.random.default_rng(42)
    w_true = np.array([-0.3, 0.5]); sig = 0.2; tau2 = 0.5
    Nmax = 20
    x = rng.uniform(-1, 1, Nmax)
    y = w_true[0] + w_true[1] * x + rng.normal(0, sig, Nmax)
    fig, axs = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.35))
    g = np.linspace(-1, 1, 241)
    W0, W1 = np.meshgrid(g, g)
    grid = np.stack([W0, W1], -1)
    for col, N in enumerate([0, 1, 2, 20]):
        Phi = np.c_[np.ones(N), x[:N]]
        m, S = posterior(Phi, y[:N], sig ** 2, tau2)
        Si = np.linalg.inv(S)
        d = grid - m
        dens = np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, Si, d))
        ax = axs[0, col]
        ax.contourf(W0, W1, dens, levels=np.linspace(0.02, 1, 12), cmap=lm.cmap(), alpha=0.75)
        ax.contour(W0, W1, dens, levels=[np.exp(-0.5 * 4), np.exp(-0.5)], colors=lm.ACCENT, linewidths=0.6)
        ax.plot(*w_true, marker="+", ms=8, mew=1.4, color=lm.INK)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=7)
        ax.set_title("prior" if N == 0 else f"after $N={N}$", fontsize=9)
        if col == 0:
            ax.set_ylabel("$w_1$ (slope)")
        ax.set_xlabel("$w_0$ (intercept)", fontsize=8, labelpad=1)
        print(N, "m", m.round(3), "sd", np.sqrt(np.diag(S)).round(3))
        bx = axs[1, col]
        ws = rng.multivariate_normal(m, S, 6)
        xx = np.array([-1, 1])
        for wv in ws:
            bx.plot(xx, wv[0] + wv[1] * xx, color=lm.ACCENT, lw=1.0, alpha=0.75)
        bx.scatter(x[:N], y[:N], s=14 if N < 5 else 9, facecolor="white", edgecolor=lm.BLUE, lw=1.0, zorder=5)
        bx.set_xlim(-1, 1); bx.set_ylim(-1.2, 1.2); bx.set_aspect("equal")
        bx.set_xticks([-1, 0, 1]); bx.set_yticks([-1, 0, 1]); bx.tick_params(labelsize=7)
        bx.set_xlabel("$x$", fontsize=8, labelpad=1)
        if col == 0:
            bx.set_ylabel("$y$")
    axs[0, 0].annotate("true $\\mathbf{w}$", xy=w_true, xytext=(0.05, 0.8), fontsize=7.5,
                       arrowprops=dict(arrowstyle="-|>", lw=0.7, color=lm.INK, shrinkB=4))
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    lm.save(fig, __file__, "ch02_bayes_strip")


def gauss_basis(x, centres, s):
    return np.exp(-(x[:, None] - centres[None, :]) ** 2 / (2 * s ** 2))


def fig_predictive():
    rng = np.random.default_rng(8)
    sig = 0.2; tau2 = 1.0
    x = np.r_[rng.uniform(0.0, 0.32, 8), rng.uniform(0.68, 1.0, 8)]
    y = np.sin(2 * np.pi * x) + rng.normal(0, sig, x.size)
    centres = np.linspace(0, 1, 9); s = 0.1
    Phi = gauss_basis(x, centres, s)
    m, S = posterior(Phi, y, sig ** 2, tau2)
    xx = np.linspace(-0.08, 1.42, 600)
    P = gauss_basis(xx, centres, s)
    mean = P @ m
    var_w = np.einsum("ij,jk,ik->i", P, S, P)
    sd = np.sqrt(sig ** 2 + var_w)
    print("sd at x=1.3:", sd[np.argmin(abs(xx - 1.3))].round(3), "mean:", mean[np.argmin(abs(xx - 1.3))].round(3))
    print("pred sd range", sd.min().round(3), sd.max().round(3), "at x=0.5:", sd[np.argmin(abs(xx - 0.5))].round(3))
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axs[0]
    ax.fill_between(xx, mean - 2 * sd, mean + 2 * sd, color=lm.ACCENT, alpha=0.12, lw=0)
    ax.fill_between(xx, mean - sd, mean + sd, color=lm.ACCENT, alpha=0.20, lw=0)
    ax.plot(xx, np.sin(2 * np.pi * xx), color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
    ax.plot(xx, mean, color=lm.ACCENT, lw=1.8)
    ax.scatter(x, y, s=14, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.5)
    ax.set_xlim(-0.08, 1.42); ax.set_ylim(-2.1, 2.55)
    ax.axvspan(1.0, 1.42, color="#eeeeee", zorder=0, lw=0)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title("(a) predictive mean with $\\pm1$ and $\\pm2$ sd bands", loc="left", fontsize=9)
    ax.text(0.5, 2.2, "no data here: the band widens", fontsize=8, ha="center", va="bottom")
    lm.annotate(ax, "beyond the last bump:\nback to the noise floor,\nmean falls to 0", xy=(1.3, 0.25), xytext=(1.03, 1.3))
    ax.text(0.5, -1.95, "dashed: true function", fontsize=7.5, color="#777", ha="center")
    bx = axs[1]
    bx.fill_between(xx, 0, sig, color=lm.GRAY, alpha=0.25, lw=0)
    bx.fill_between(xx, sig, sd, color=lm.ACCENT, alpha=0.22, lw=0)
    bx.plot(xx, sd, color=lm.ACCENT, lw=1.6)
    bx.axhline(sig, color=lm.GRAY, lw=0.9)
    bx.plot(x, np.full_like(x, 0.012), "|", color=lm.BLUE, ms=6, mew=1.0)
    bx.set_xlim(-0.08, 1.42)
    bx.axvspan(1.0, 1.42, color="#eeeeee", zorder=0, lw=0); bx.set_ylim(0, sd.max() * 1.12)
    bx.set_xlabel("$x$"); bx.set_ylabel("predictive sd")
    bx.set_title("(b) sources of uncertainty", loc="left", fontsize=9)
    bx.text(0.5, sig * 0.5, "noise $\\sigma$ (irreducible)", fontsize=7.5, ha="center", va="center", color="#555")
    lm.annotate(bx, "uncertainty\nabout $\\mathbf{w}$", xy=(0.56, 0.5), xytext=(0.7, 0.68), color=lm.ACCENT)
    fig.tight_layout(w_pad=1.2)
    lm.save(fig, __file__, "ch02_predictive")


if __name__ == "__main__":
    fig_strip()
    fig_predictive()
