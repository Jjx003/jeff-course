"""Chapter 4: generative classifiers with Gaussian class-conditionals.
(a) Shared covariance (LDA): mu0 = (0,0), mu1 = (2,1), Sigma = [[1,.5],[.5,1]],
    equal priors. Log-odds = w.x + b with w = Sigma^{-1}(mu1 - mu0) = (2, 0),
    b = -2, so the boundary is the vertical line x1 = 1.
(b) Different covariances (QDA): the quadratic terms no longer cancel and the
    boundary is a conic. Samples are synthetic (seeded) and only decorate.
Figure: ch04_lda."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import lmstyle as lm

lm.setup(accent="A93226")


def log_gauss(X, mu, S):
    Si = np.linalg.inv(S)
    d = X - mu
    return -0.5 * np.einsum("...i,ij,...j->...", d, Si, d) - 0.5 * np.log(np.linalg.det(2 * np.pi * S))


def ellipse(ax, mu, S, k, color, lw=0.9, ls="-"):
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    e = Ellipse(mu, 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=ang,
                fill=False, color=color, lw=lw, ls=ls)
    ax.add_patch(e)


def panel(ax, mu0, S0, mu1, S1, rng, title, lim):
    g1 = np.linspace(*lim[0], 400); g2 = np.linspace(*lim[1], 400)
    G1, G2 = np.meshgrid(g1, g2)
    G = np.stack([G1, G2], -1)
    a = log_gauss(G, mu1, S1) - log_gauss(G, mu0, S0)   # equal priors
    post = 1 / (1 + np.exp(-a))
    ax.contourf(G1, G2, post, levels=np.linspace(0, 1, 21), cmap=lm.cmap("diverging"), alpha=0.32)
    ax.contour(G1, G2, post, levels=[0.1, 0.9], colors="#666666", linewidths=0.6, linestyles="dashed")
    ax.contour(G1, G2, post, levels=[0.5], colors=lm.INK, linewidths=1.5)
    for mu, S, col in ((mu0, S0, lm.BLUE), (mu1, S1, lm.CORAL)):
        P = rng.multivariate_normal(mu, S, 40)
        ax.scatter(P[:, 0], P[:, 1], s=7, color=col, alpha=0.8, lw=0, zorder=3)
        for k in (1, 2):
            ellipse(ax, mu, S, k, col, lw=1.0 if k == 1 else 0.7)
        ax.plot(*mu, marker="+", ms=7, mew=1.5, color=col, zorder=4)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$", labelpad=1)
    ax.set_title(title, fontsize=8.5, loc="left")
    return post


def fig_lda():
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.85), gridspec_kw=dict(wspace=0.25))
    lim = ((-2.6, 4.6), (-2.6, 3.6))
    S = np.array([[1, 0.5], [0.5, 1]])
    mu0 = np.array([0., 0.]); mu1 = np.array([2., 1.])
    panel(axs[0], mu0, S, mu1, S, rng, "(a) shared covariance: a straight boundary", lim)
    w = np.linalg.solve(S, mu1 - mu0)
    print("LDA w =", w, " b =", -0.5 * mu1 @ np.linalg.solve(S, mu1))
    ax = axs[0]
    ax.plot([mu0[0], mu1[0]], [mu0[1], mu1[1]], color=lm.INK, lw=0.8, ls=":")
    ax.annotate("", xy=(2.0, 3.1), xytext=(1.0, 3.1),
                arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.3))
    ax.text(1.12, 3.22, "$\\mathbf{w} = (2, 0)$", color=lm.ACCENT, fontsize=8)
    ax.text(1.08, -2.35, "$x_1 = 1$", fontsize=7.5, color=lm.INK)
    lm.annotate(ax, "line joining\nthe means", (1.35, 0.68), (2.65, -1.4), color="#555555")

    S0 = np.array([[0.35, 0.0], [0.0, 0.35]])
    S1 = np.array([[2.0, 0.7], [0.7, 1.3]])
    m0b = np.array([0.0, 0.2]); m1b = np.array([1.4, 0.8])
    panel(axs[1], m0b, S0, m1b, S1, rng, "(b) different covariances: a curved one", lim)
    lm.annotate(axs[1], "$p(y{=}1\\mid\\mathbf{x}) = 0.5$", (-1.05, 0.95), (-2.4, 2.9), color=lm.INK)
    lm.save(fig, __file__, "ch04_lda")


if __name__ == "__main__":
    fig_lda()
