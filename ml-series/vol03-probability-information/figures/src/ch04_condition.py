"""Chapter 4: marginals and conditionals of a Gaussian.
Figures: ch04_slice (marginal = shadow, conditional = renormalized slice),
ch04_regression (conditional means on a line; regression to the mean, with
synthetic heights)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(11)


def npdf(x, mu=0.0, s=1.0):
    return np.exp(-(x - mu) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)


def ellipse(ax, mu, S, k, **kw):
    lam, U = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * k * np.sqrt(lam[1]), 2 * k * np.sqrt(lam[0]), angle=ang, fill=False, **kw))


# ------------------------------------------------------------------- slice
def fig_slice():
    s1, s2, rho = 1.5, 1.0, 0.75
    S = np.array([[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]])
    a = 2.0
    cm_ = rho * s2 / s1 * a
    cs = s2 * np.sqrt(1 - rho ** 2)
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1.35], height_ratios=[1.0, 3.0], wspace=0.05, hspace=0.06)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)
    g1 = np.linspace(-4.5, 4.5, 300); g2 = np.linspace(-3.2, 3.2, 300)
    X1, X2 = np.meshgrid(g1, g2)
    P = stats.multivariate_normal([0, 0], S).pdf(np.dstack([X1, X2]))
    lv = np.linspace(0.004, P.max(), 12)
    ax.contourf(X1, X2, P, levels=np.append(lv, P.max() * 1.01), cmap=lm.cmap(), alpha=0.95)
    ax.contour(X1, X2, P, levels=lv[::2], colors="white", linewidths=0.45, alpha=0.8)
    # regression line
    ax.plot(g1, rho * s2 / s1 * g1, color="#333333", lw=0.8, ls=(0, (4, 2)))
    ax.text(-4.3, -2.6, r"$\mathbb{E}[x_2\,|\,x_1]$", fontsize=8, color="#333333")
    # slice line
    ax.axvline(a, color=lm.CORAL, lw=1.2)
    ax.scatter([a], [cm_], color=lm.CORAL, s=16, zorder=5)
    ax.text(a + 0.12, 2.75, "$x_1=a$", color=lm.CORAL, fontsize=8)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_xlim(-4.5, 4.5); ax.set_ylim(-3.2, 3.2)
    # top: marginal of x1
    axt.plot(g1, npdf(g1, 0, s1), color=A, lw=1.4)
    axt.fill_between(g1, 0, npdf(g1, 0, s1), color=A, alpha=0.18, lw=0)
    axt.axvline(a, color=lm.CORAL, lw=1.0)
    axt.set_ylim(0, 0.32); axt.set_yticks([])
    axt.spines["left"].set_visible(False)
    axt.tick_params(labelbottom=False)
    axt.text(-4.3, 0.2, "marginal $p(x_1)$", fontsize=8, color=A)
    # right: marginal of x2 vs conditional
    axr.plot(npdf(g2, 0, s2), g2, color=A, lw=1.3)
    axr.fill_betweenx(g2, 0, npdf(g2, 0, s2), color=A, alpha=0.18, lw=0)
    axr.plot(npdf(g2, cm_, cs), g2, color=lm.CORAL, lw=1.5)
    axr.fill_betweenx(g2, 0, npdf(g2, cm_, cs), color=lm.CORAL, alpha=0.2, lw=0)
    axr.set_xlim(0, 0.68); axr.set_xticks([])
    axr.spines["bottom"].set_visible(False)
    axr.tick_params(labelleft=False)
    axr.text(0.36, -2.75, "marginal\n$p(x_2)$:\nthe shadow", fontsize=7.5, color=A, ha="center")
    axr.text(0.36, 2.25, "conditional\n$p(x_2\\,|\\,x_1=a)$:\nthe slice", fontsize=7.5, color=lm.CORAL, ha="center")
    lm.save(fig, __file__, "ch04_slice")


# -------------------------------------------------------------- regression
def fig_regression():
    m, s, rho = 175.0, 7.0, 0.5
    S = s * s * np.array([[1, rho], [rho, 1]])
    XY = rng.multivariate_normal([m, m], S, size=350)
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 3.2))
    ax.scatter(XY[:, 0], XY[:, 1], s=3, color=lm.GRAY, alpha=0.55, lw=0, zorder=1)
    for k, al in [(1, 0.9), (2, 0.5)]:
        ellipse(ax, (m, m), S, k, ec=A, lw=1.0, alpha=al, zorder=2)
    xs = np.linspace(150, 197, 10)
    ax.plot(xs, xs, color="#999999", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(198.0, 197.5, "$y=x$", color="#777777", fontsize=8, ha="left", va="center")
    ax.plot(xs, m + rho * (xs - m), color=A, lw=1.6, zorder=3)
    ax.text(197.3, 187.5, "$\\mathbb{E}[Y\\,|\\,X=x]$\nslope $\\rho=0.5$", color=A, fontsize=8, ha="left", va="center")
    cs = s * np.sqrt(1 - rho ** 2)
    yy = np.linspace(m - 22, m + 22, 300)
    for x0 in (161.0, 175.0, 189.0):
        cmean = m + rho * (x0 - m)
        d = npdf(yy, cmean, cs)
        w = 42 * d  # sideways bell, width in cm units
        ax.fill_betweenx(yy, x0, x0 + w, color=lm.CORAL, alpha=0.22, lw=0, zorder=4)
        ax.plot(x0 + w, yy, color=lm.CORAL, lw=1.1, zorder=4)
        ax.plot([x0, x0], [yy[0], yy[-1]], color=lm.CORAL, lw=0.6, alpha=0.6, zorder=4)
        ax.scatter([x0], [cmean], color=lm.CORAL, s=16, zorder=6, ec="white", lw=0.5)
    lm.annotate(ax, "fathers at 189 cm:\nsons average 182 cm", xy=(189.3, 181.6), xytext=(185.5, 156), color=lm.CORAL,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4), zorder=10)
    lm.annotate(ax, "fathers at 161 cm:\nsons average 168 cm", xy=(160.6, 168.6), xytext=(150.8, 192.5), color=lm.CORAL,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4), zorder=10)
    ax.set_xlim(150, 208); ax.set_ylim(148, 202)
    ax.set_aspect("equal")
    ax.set_xlabel("father's height $x$ (cm)"); ax.set_ylabel("son's height $y$ (cm)")
    lm.save(fig, __file__, "ch04_regression")


if __name__ == "__main__":
    fig_slice()
    fig_regression()
