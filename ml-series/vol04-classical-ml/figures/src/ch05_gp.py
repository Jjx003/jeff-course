"""Chapter 5: Gaussian processes (squared-exponential / RBF kernel
k(x, x') = tau^2 exp(-(x - x')^2 / (2 ell^2))).
  ch05_gp_prior      (a) the covariance matrix on a grid; (b), (c) functions
                     drawn from the prior for two lengthscales.
  ch05_gp_two        the two-point worked example: x = (0, 1), y = (1, 2),
                     tau = 1, ell = 1, sigma^2 = 0.1.  The posterior mean is a
                     weighted sum of two bumps, a_n k(x_n, x).
  ch05_gp_posterior  posterior after 0, 1, 3 and 10 observations.
  ch05_marglik       log marginal likelihood against the lengthscale, split
                     into its data-fit and complexity terms, and the fits at
                     three lengthscales.
Data are synthetic (seeded)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def kern(a, b, ell=1.0, tau=1.0):
    return tau ** 2 * np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ell ** 2))


def posterior(X, y, Xs, ell, tau, s2):
    Ky = kern(X, X, ell, tau) + s2 * np.eye(len(X))
    L = np.linalg.cholesky(Ky)
    Ks = kern(X, Xs, ell, tau)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    mu = Ks.T @ alpha
    V = np.linalg.solve(L, Ks)
    cov = kern(Xs, Xs, ell, tau) - V.T @ V
    return mu, cov, alpha


def sample(rng, mu, cov, n):
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(len(mu)))
    return mu[:, None] + L @ rng.standard_normal((len(mu), n))


def truth(x):
    return np.sin(2.0 * x) + 0.35 * x


# ------------------------------------------------------------------ prior
def fig_prior():
    rng = np.random.default_rng(8)
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05),
                            gridspec_kw=dict(wspace=0.3, width_ratios=[0.8, 1.1, 1.1]))
    xg = np.linspace(-3, 3, 121)
    ax = axs[0]
    K = kern(xg, xg, 1.0)
    ax.imshow(K, extent=(-3, 3, 3, -3), cmap=lm.cmap(), vmin=0, vmax=1, aspect="auto")
    ax.set_xlabel("$x'$", labelpad=1); ax.set_ylabel("$x$", labelpad=1)
    ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
    ax.set_title("(a) $k(x, x')$, $\\ell = 1$", fontsize=8.5, loc="left")
    ax.text(1.5, -2.0, "far apart:\nuncorrelated", fontsize=7, ha="center", color=lm.INK)
    ax.text(-0.9, 1.25, "nearby:\ncorrelated", fontsize=7, ha="center", color="white", rotation=-45)
    cols = [lm.ACCENT, lm.BLUE, lm.GOLD, lm.GREEN, lm.PURPLE]
    for ax, ell, ttl in ((axs[1], 1.0, "(b) prior draws, $\\ell = 1$"),
                         (axs[2], 0.3, "(c) prior draws, $\\ell = 0.3$")):
        F = sample(rng, np.zeros_like(xg), kern(xg, xg, ell), 5)
        ax.fill_between(xg, -2, 2, color=lm.GRAY, alpha=0.12, lw=0)
        for i in range(5):
            ax.plot(xg, F[:, i], color=cols[i], lw=1.1)
        ax.axhline(0, color="#999999", lw=0.6, ls=":")
        ax.set_xlim(-3, 3); ax.set_ylim(-3.1, 3.1)
        ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$f(x)$", labelpad=0)
        ax.set_title(ttl, fontsize=8.5, loc="left")
    axs[1].text(2.95, -2.85, "grey: $\\pm 2$ prior sd", ha="right", fontsize=7, color="#555555")
    lm.save(fig, __file__, "ch05_gp_prior")


# ------------------------------------------------------------------ worked example
def fig_two():
    X = np.array([0.0, 1.0]); y = np.array([1.0, 2.0])
    xg = np.linspace(-2.2, 3.4, 400)
    mu, cov, a = posterior(X, y, xg, 1.0, 1.0, 0.1)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    print("two-point: a =", a)
    for xs in (0.5, 2.0):
        m, c, _ = posterior(X, y, np.array([xs]), 1.0, 1.0, 0.1)
        print(f"  x*={xs}: mean={m[0]:.4f} var={c[0,0]:.4f}")
    fig, ax = lm.figure("text", aspect=0.52)
    ax.fill_between(xg, mu - 2 * sd, mu + 2 * sd, color=lm.ACCENT, alpha=0.12, lw=0)
    b1 = a[0] * kern(np.array([0.0]), xg)[0]; b2 = a[1] * kern(np.array([1.0]), xg)[0]
    ax.plot(xg, b1, color=lm.BLUE, lw=1.0, ls="--")
    ax.plot(xg, b2, color=lm.GOLD, lw=1.0, ls="--")
    ax.plot(xg, mu, color=lm.ACCENT, lw=2.0)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.scatter(X, y, s=28, color=lm.INK, zorder=5)
    for xs in (0.5, 2.0):
        m, c, _ = posterior(X, y, np.array([xs]), 1.0, 1.0, 0.1)
        ax.errorbar([xs], m, yerr=2 * np.sqrt(c[0]), fmt="o", ms=4, color=lm.CORAL, capsize=2.5, lw=1.0, zorder=6)
    ax.text(2.1, 2.95, "$x_\\star = 2$: mean 1.13, sd 0.78", fontsize=7.5, color=lm.CORAL, va="top")
    lm.annotate(ax, "$x_\\star = 0.5$: mean 1.55, sd 0.30", (0.5, 1.92), (-2.1, 2.75), color=lm.CORAL)
    ax.text(-1.0, -0.42, "$a_1 k(0, x)$, $a_1 = -0.13$", color=lm.BLUE, fontsize=7.5, ha="center")
    lm.annotate(ax, "$a_2 k(1, x)$, $a_2 = 1.89$", (2.45, 0.66), (2.4, 1.6), color=lm.WARN)
    ax.text(-2.1, 1.05, "mean = sum\nof the bumps", color=lm.ACCENT, fontsize=7.5)
    ax.set_xlim(-2.2, 3.4); ax.set_ylim(-0.8, 3.2)
    ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$")
    lm.save(fig, __file__, "ch05_gp_two")


# ------------------------------------------------------------------ posterior strip
def fig_posterior():
    rng = np.random.default_rng(1)
    Xall = np.array([0.6, -1.9, 2.1, -0.4, 1.3, -2.6, 0.1, 2.7, -1.2, 1.8])
    s = 0.15
    yall = truth(Xall) + rng.normal(0, s, len(Xall))
    xg = np.linspace(-3, 3, 241)
    ell, tau = 0.8, 1.0
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.75), sharey=True,
                            gridspec_kw=dict(wspace=0.07))
    for ax, n in zip(axs, (0, 1, 3, 10)):
        if n == 0:
            mu = np.zeros_like(xg); cov = kern(xg, xg, ell, tau)
        else:
            mu, cov, _ = posterior(Xall[:n], yall[:n], xg, ell, tau, s ** 2)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        ax.fill_between(xg, mu - 2 * sd, mu + 2 * sd, color=lm.ACCENT, alpha=0.13, lw=0)
        F = sample(rng, mu, cov, 3)
        for i, c in enumerate((lm.BLUE, lm.GOLD, lm.PURPLE)):
            ax.plot(xg, F[:, i], color=c, lw=0.7, alpha=0.9)
        ax.plot(xg, truth(xg), color=lm.INK, lw=0.8, ls=":")
        ax.plot(xg, mu, color=lm.ACCENT, lw=1.7)
        if n:
            ax.scatter(Xall[:n], yall[:n], s=14, color=lm.INK, zorder=5, edgecolor="white", lw=0.4)
        ax.set_xlim(-3, 3); ax.set_ylim(-3.0, 3.0)
        ax.set_xticks([-2, 0, 2]); ax.set_xlabel("$x$", labelpad=1)
        lab = "prior" if n == 0 else f"{n} point" + ("s" if n > 1 else "")
        ax.set_title(f"({'abcd'[[0,1,3,10].index(n)]}) {lab}", fontsize=8.5, loc="left")
    axs[0].set_ylabel("$f(x)$", labelpad=0)
    lm.annotate(axs[3], "truth", (-0.85, truth(-0.85)), (-2.6, 2.1), color=lm.INK)
    lm.save(fig, __file__, "ch05_gp_posterior")


# ------------------------------------------------------------------ marginal likelihood
def fig_marglik():
    rng = np.random.default_rng(12)
    N = 20
    X = np.sort(rng.uniform(-3, 3, N))
    s = 0.2
    y = truth(X) + rng.normal(0, s, N)
    tau = 1.0
    ells = np.exp(np.linspace(np.log(0.05), np.log(10), 300))
    fit, comp = [], []
    for ell in ells:
        Ky = kern(X, X, ell, tau) + s ** 2 * np.eye(N)
        L = np.linalg.cholesky(Ky)
        al = np.linalg.solve(L.T, np.linalg.solve(L, y))
        fit.append(-0.5 * y @ al)
        comp.append(-np.log(np.diag(L)).sum())
    fit = np.array(fit); comp = np.array(comp)
    const = -0.5 * N * np.log(2 * np.pi)
    lml = fit + comp + const
    best = ells[np.argmax(lml)]
    print(f"marglik: best ell = {best:.3f}, log ML = {lml.max():.2f}")
    for e in (0.1, best, 3.0):
        i = np.argmin(abs(ells - e)); print(f"  ell={ells[i]:.3f}: fit={fit[i]:.2f} comp={comp[i]:.2f} lml={lml[i]:.2f}")
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1], wspace=0.28, hspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(ells, fit, color=lm.BLUE, lw=1.3)
    ax.plot(ells, comp, color=lm.GOLD, lw=1.3)
    ax.plot(ells, lml, color=lm.ACCENT, lw=2.0)
    ax.axvline(best, color="#999999", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_ylim(-60, 42)
    ax.set_xlabel("lengthscale $\\ell$ (log scale)")
    ax.set_title("(a) the evidence for each $\\ell$", fontsize=8.5, loc="left")
    ax.text(0.06, -52, "data fit\n$-\\frac{1}{2}\\mathbf{y}^{\\mathsf{T}}\\mathbf{K}_y^{-1}\\mathbf{y}$",
            color=lm.BLUE, fontsize=7.5)
    ax.text(0.9, 30, "complexity  $-\\frac{1}{2}\\log\\det\\mathbf{K}_y$", color=lm.WARN, fontsize=7.5)
    ax.text(0.06, 21, "log evidence", color=lm.ACCENT, fontsize=7.5)
    xg = np.linspace(-3.2, 3.2, 300)
    spots = [(0.1, "(b) $\\ell = 0.1$"), (best, f"(c) best, $\\ell = {best:.2f}$"), (3.0, "(d) $\\ell = 3$")]
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 1])]
    axl = fig.add_subplot(gs[1, 2]); axl.axis("off")
    for axp, (e, ttl) in zip(axes, spots):
        mu, cov, _ = posterior(X, y, xg, e, tau, s ** 2)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None) + s ** 2)
        axp.fill_between(xg, mu - 2 * sd, mu + 2 * sd, color=lm.ACCENT, alpha=0.13, lw=0)
        axp.plot(xg, mu, color=lm.ACCENT, lw=1.3)
        axp.scatter(X, y, s=6, color=lm.INK, zorder=4)
        axp.set_xlim(-3.2, 3.2); axp.set_ylim(-3, 3); axp.set_xticks([]); axp.set_yticks([])
        axp.set_title(ttl, fontsize=8, loc="left")
        i = np.argmin(abs(ells - e))
        axp.text(3.1, -2.85, f"log evidence ${lml[i]:.0f}$", ha="right", fontsize=7, color="#444444")
    axl.text(0.02, 0.85, "bands: $\\pm 2$ sd for a\nnew noisy observation\n\n"
             "(b) wiggles through every\npoint; (d) is too stiff\nto follow the data",
             fontsize=7, va="top", color="#444444", transform=axl.transAxes)
    lm.save(fig, __file__, "ch05_marglik")


if __name__ == "__main__":
    fig_prior()
    fig_two()
    fig_posterior()
    fig_marglik()
