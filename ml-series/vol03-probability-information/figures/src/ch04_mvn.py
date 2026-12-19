"""Chapter 4: the multivariate Gaussian.
Figures: ch04_recipe (z -> stretch -> rotate -> shift builds any 2-D
Gaussian), ch04_gallery (covariance matrices and their ellipses),
ch04_bubble (probability inside k-sigma ellipsoids, and the radius of a
high-dimensional standard Gaussian)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(7)


def ellipse(ax, mu, S, k, **kw):
    lam, U = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    e = Ellipse(mu, 2 * k * np.sqrt(lam[1]), 2 * k * np.sqrt(lam[0]), angle=ang, fill=False, **kw)
    ax.add_patch(e)


# ------------------------------------------------------------------ recipe
def fig_recipe():
    n = 400
    Z = rng.standard_normal((n, 2))
    lam = np.array([8.0, 2.0])
    th = np.pi / 4
    U = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    mu = np.array([2.0, 1.0])
    stages = [Z, Z * np.sqrt(lam), (Z * np.sqrt(lam)) @ U.T, (Z * np.sqrt(lam)) @ U.T + mu]
    covs = [np.eye(2), np.diag(lam), U @ np.diag(lam) @ U.T, U @ np.diag(lam) @ U.T]
    mus = [np.zeros(2), np.zeros(2), np.zeros(2), mu]
    titles = [r"(a) $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$",
              r"(b) stretch: $\mathbf{\Lambda}^{1/2}\mathbf{z}$",
              r"(c) rotate: $\mathbf{U}\mathbf{\Lambda}^{1/2}\mathbf{z}$",
              r"(d) shift: $\boldsymbol{\mu}+\mathbf{U}\mathbf{\Lambda}^{1/2}\mathbf{z}$"]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95))
    hl = 17  # one highlighted sample to follow
    for ax, P, S, m, t in zip(axes, stages, covs, mus, titles):
        ax.scatter(P[:, 0], P[:, 1], s=2.4, color=A, alpha=0.5, lw=0)
        for k, a in [(1, 1.0), (2, 0.55)]:
            ellipse(ax, m, S, k, ec=A, lw=1.0, alpha=a)
        ax.scatter([P[hl, 0]], [P[hl, 1]], s=18, color=lm.CORAL, zorder=6, lw=0.5, ec="white")
        ax.axhline(0, color="#DDDDDD", lw=0.5, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_xlim(-6.5, 6.5); ax.set_ylim(-6.5, 6.5); ax.set_aspect("equal")
        ax.set_xticks([-5, 0, 5]); ax.set_yticks([-5, 0, 5])
        ax.tick_params(labelsize=7)
        ax.set_title(t, fontsize=8, loc="left")
    # eigen-axes in (c)
    ax = axes[2]
    import matplotlib.patheffects as pe
    halo = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
    for i, c in [(0, lm.CORAL), (1, lm.BLUE)]:
        v = U[:, i] * np.sqrt(lam[i]) * (1 if i == 0 else -1)
        ax.annotate("", xy=v, xytext=(0, 0), zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0,
                                    path_effects=halo))
    bb = dict(fc="white", ec="none", alpha=0.9, pad=0.3)
    ax.text(-0.2, 3.5, r"$\sqrt{8}\,\mathbf{u}_1$", color=lm.CORAL, fontsize=7.5, bbox=bb, ha="right", zorder=9)
    ax.text(1.4, -2.3, r"$\sqrt{2}\,\mathbf{u}_2$", color=lm.BLUE, fontsize=7.5, bbox=bb, zorder=9)
    axes[3].scatter([mu[0]], [mu[1]], marker="+", s=40, color="#222222", zorder=7)
    axes[3].text(mu[0] + 0.6, mu[1] - 1.9, r"$\boldsymbol{\mu}$", fontsize=8.5,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.2))
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch04_recipe")


# ----------------------------------------------------------------- gallery
def fig_gallery():
    cases = [
        (np.eye(2), "(a) spherical", "$\\Sigma_{11}=\\Sigma_{22}=1$\n$\\Sigma_{12}=0$"),
        (np.diag([3.0, 0.4]), "(b) axis-aligned", "$\\Sigma_{11}=3,\\ \\Sigma_{22}=0.4$\n$\\Sigma_{12}=0$"),
        (np.array([[1.0, 0.8], [0.8, 1.0]]), r"(c) $\rho=0.8$", "$\\Sigma_{11}=\\Sigma_{22}=1$\n$\\Sigma_{12}=0.8$"),
        (np.array([[2.0, -0.9], [-0.9, 0.8]]), r"(d) $\rho\approx-0.71$", "$\\Sigma_{11}=2,\\ \\Sigma_{22}=0.8$\n$\\Sigma_{12}=-0.9$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 2.1))
    for ax, (S, t, mtx) in zip(axes, cases):
        X = rng.multivariate_normal([0, 0], S, size=500)
        ax.scatter(X[:, 0], X[:, 1], s=1.8, color=lm.GRAY, alpha=0.55, lw=0)
        for k, a in [(1, 1.0), (2, 0.7), (3, 0.4)]:
            ellipse(ax, (0, 0), S, k, ec=A, lw=1.1, alpha=a)
        lam, U = np.linalg.eigh(S)
        for i, c in [(1, lm.CORAL), (0, lm.BLUE)]:
            v = U[:, i] * np.sqrt(lam[i])
            ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0))
        ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.6, 4.6); ax.set_aspect("equal")
        ax.set_xticks([-4, 0, 4]); ax.set_yticks([-4, 0, 4]); ax.tick_params(labelsize=7)
        ax.set_title(t, fontsize=8.5, loc="left")
        ax.set_xlabel(mtx.replace("\n", ",  "), fontsize=7.2, labelpad=2)
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch04_gallery")


# ------------------------------------------------------------------ bubble
def fig_bubble():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    k = np.linspace(0, 4.2, 400)
    Ds = [(1, A), (2, lm.BLUE), (3, lm.PURPLE), (10, lm.CORAL)]
    for D, c in Ds:
        ax.plot(k, stats.chi2.cdf(k ** 2, D), color=c, lw=1.5)
    # direct labels sitting on their own curves (white box interrupts the line)
    onb = dict(fc="white", ec="none", pad=0.15)
    for D, c, kk in [(1, A, 0.45), (2, lm.BLUE, 1.1), (3, lm.PURPLE, 1.62), (10, lm.CORAL, 3.25)]:
        ax.text(kk, stats.chi2.cdf(kk ** 2, D), f"$D={D}$", color=c, fontsize=7.5,
                ha="center", va="center", bbox=onb, zorder=4)
    ax.axvline(2, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
    for D, c in Ds[:2]:
        p = stats.chi2.cdf(4, D)
        ax.scatter([2], [p], color=c, s=12, zorder=5)
    lm.annotate(ax, "95.4%", xy=(1.98, 0.954), xytext=(0.95, 0.96), color=A)
    lm.annotate(ax, "86.5%", xy=(2.03, 0.86), xytext=(2.45, 0.70), color=lm.BLUE)
    ax.set_xlim(0, 4.2); ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$k$ (Mahalanobis radius)")
    ax.set_ylabel("probability inside")
    ax.set_title(r"(a) mass inside the $k$-$\sigma$ ellipsoid", loc="left", fontsize=8.5)
    ax = axes[1]
    r = np.linspace(0, 36, 3000)
    for D, c in [(1, A), (2, lm.BLUE), (10, lm.CORAL), (100, lm.PURPLE), (1000, lm.GOLD)]:
        d = stats.chi(D).pdf(r)
        ax.plot(r, d, color=c, lw=1.4)
        ax.fill_between(r, 0, d, color=c, alpha=0.12, lw=0)
        pk = r[np.argmax(d)]
        pos = {1: (0.9, 0.79, "left"), 2: (1.3, 0.64, "left"), 10: (4.1, 0.48, "left")}
        x_, y_, ha = pos.get(D, (pk, d.max() + 0.03, "center"))
        ax.text(x_, y_, f"$D={D}$", color=c, fontsize=7.5, ha=ha)
    for D in (10, 100, 1000):
        ax.plot([np.sqrt(D)] * 2, [0, 0.02], color="#555555", lw=0.8)
    lm.annotate(ax, r"peaks near $\sqrt{D}$:" "\n" r"$\sqrt{1000}\approx31.6$", xy=(30.6, 0.45), xytext=(15.5, 0.72), color="#555555")
    ax.set_xlim(0, 36); ax.set_ylim(0, 0.92)
    ax.set_xlabel(r"distance from the mean, $\|\mathbf{z}\|$")
    ax.set_ylabel("density")
    ax.set_title(r"(b) where the samples of $\mathcal{N}(\mathbf{0},\mathbf{I}_D)$ live", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch04_bubble")


if __name__ == "__main__":
    fig_recipe()
    fig_gallery()
    fig_bubble()
