"""Chapter 2: continuous random variables.
Figures: ch02_hist_to_density (histograms of S = U1 + U2 converging to the
triangular density), ch02_pdf_cdf (area under the density = height of the CDF),
ch02_square_region (why P(S <= s) = s^2/2), ch02_cov1d (pushing a uniform
through y = x^2), ch02_cov2d (a linear map scales area by |det A|)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(2)


def tri(s):
    return np.where((s >= 0) & (s <= 1), s, np.where((s > 1) & (s <= 2), 2 - s, 0.0))


def tri_cdf(s):
    s = np.asarray(s, float)
    return np.where(s < 0, 0, np.where(s <= 1, s**2 / 2, np.where(s <= 2, 1 - (2 - s)**2 / 2, 1)))


def fig_hist():
    cfg = [(100, 4), (1000, 10), (10_000, 25), (1_000_000, 100)]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.75), sharey=True)
    xs = np.linspace(0, 2, 400)
    for ax, (n, bins) in zip(axes, cfg):
        S = rng.random(n) + rng.random(n)
        ax.hist(S, bins=bins, range=(0, 2), density=True, color=A, alpha=0.75,
                edgecolor="white", lw=0.4 if bins < 60 else 0.0, zorder=2)
        ax.plot(xs, tri(xs), color=lm.CORAL, lw=1.3, zorder=3)
        ax.set_xlim(0, 2); ax.set_ylim(0, 1.25)
        ax.set_xticks([0, 1, 2])
        label = f"{n:,}" if n < 1_000_000 else "1,000,000"
        ax.set_title(f"{label} samples, {bins} bins", fontsize=7.8, loc="left")
        ax.set_xlabel("$s$", labelpad=1)
    axes[0].set_ylabel("height = fraction\n/ bin width", fontsize=8)
    axes[0].set_yticks([0, 0.5, 1])
    lm.annotate(axes[3], "density\n$p(s)$", xy=(1.62, 0.38), xytext=(1.38, 0.88), color=lm.CORAL)
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch02_hist_to_density")


def fig_pdf_cdf():
    s0 = 0.7
    xs = np.linspace(-0.25, 2.25, 600)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.1),
                             gridspec_kw=dict(width_ratios=[0.78, 1.1, 1.1]))
    square_panel(axes[0])
    axes = axes[1:]
    ax = axes[0]
    ax.plot(xs, tri(xs), color=A)
    m = (xs >= 0) & (xs <= s0)
    ax.fill_between(xs[m], 0, tri(xs[m]), color=A, alpha=0.25, lw=0)
    ax.text(0.40, 0.07, f"area\n$={s0**2/2:.3f}$", ha="center", fontsize=8, color=A)
    # a thin sliver for p(s) ds
    s1, ds = 1.35, 0.06
    ax.fill_between([s1, s1 + ds], 0, [tri(s1), tri(s1 + ds)], color=lm.CORAL, alpha=0.8, lw=0)
    lm.annotate(ax, "sliver: area\n" r"$\approx p(s)\,\Delta s$", xy=(s1 + 0.04, 0.3), xytext=(1.5, 0.85),
                color=lm.CORAL)
    ax.axvline(s0, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks([0, s0, 1, 2]); ax.set_xticklabels(["0", "0.7", "1", "2"])
    ax.set_ylim(0, 1.15); ax.set_xlim(-0.25, 2.25)
    ax.set_xlabel("$s$"); ax.set_ylabel("$p(s)$")
    ax.set_title("(b) density: probability = area", loc="left", fontsize=8.5)
    ax = axes[1]
    ax.plot(xs, tri_cdf(xs), color=A)
    F0 = s0**2 / 2
    ax.plot([s0, s0], [0, F0], color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
    ax.plot([-0.25, s0], [F0, F0], color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
    ax.scatter([s0], [F0], color=A, s=20, zorder=4)
    lm.annotate(ax, f"$F(0.7)={F0:.3f}$\n= shaded area", xy=(s0 + 0.03, F0 + 0.01),
                xytext=(1.0, 0.1), color=A)
    lm.annotate(ax, "steepest where\nthe density is\nhighest ($s=1$)", xy=(1.0, 0.5), xytext=(-0.2, 0.62),
                color="#555555")
    ax.set_xticks([0, s0, 1, 2]); ax.set_xticklabels(["0", "0.7", "1", "2"])
    ax.set_ylim(0, 1.08); ax.set_xlim(-0.25, 2.25)
    ax.set_xlabel("$s$"); ax.set_ylabel(r"$F(s)=P(S\leq s)$")
    ax.set_title("(c) CDF: area so far", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch02_pdf_cdf")


def square_panel(ax):
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#777777", lw=0.8))
    s = 0.7
    ax.add_patch(Polygon([[0, 0], [s, 0], [0, s]], color=A, alpha=0.30, lw=0))
    ax.plot([s, 0], [0, s], color=A, lw=1.2)
    pts = rng.random((220, 2))
    inside = pts.sum(1) <= s
    ax.scatter(pts[~inside, 0], pts[~inside, 1], s=2, color=lm.GRAY, alpha=0.7, lw=0)
    ax.scatter(pts[inside, 0], pts[inside, 1], s=2.5, color=A, lw=0)
    ax.text(0.5, 1.04, "$u_1+u_2=0.7$", fontsize=7.5, color=A, ha="center", va="bottom")
    ax.annotate("", xy=(0.38, 0.33), xytext=(0.5, 1.03),
                arrowprops=dict(arrowstyle="-|>", color=A, lw=0.6))
    ax.set_xlim(-0.02, 1.05); ax.set_ylim(-0.02, 1.2); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("$u_1$", labelpad=0); ax.set_ylabel("$u_2$", labelpad=0)
    ax.set_title("(a) $S\\leq 0.7$ in the square", loc="left", fontsize=8.5)


def fig_cov1d():
    """Uniform X on (0,1) pushed through y = x^2."""
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 3.2], height_ratios=[3.2, 0.8],
                          wspace=0.16, hspace=0.16)
    axm = fig.add_subplot(gs[0, 1])
    axl = fig.add_subplot(gs[0, 0], sharey=axm)
    axb = fig.add_subplot(gs[1, 1], sharex=axm)
    edges = np.linspace(0, 1, 11)
    cols = [A if i % 2 == 0 else lm.GOLD for i in range(10)]
    xs = np.linspace(0, 1, 300)
    # main: the curve, with three strips traced through it
    for i in [0, 4, 8]:
        a, b = edges[i], edges[i + 1]
        poly = np.array([[a, 0], [b, 0], [b, b**2], [0, b**2], [0, a**2], [a, a**2]])
        axm.add_patch(Polygon(poly, closed=True, fc=cols[i], alpha=0.30, lw=0))
    axm.plot(xs, xs**2, color=lm.INK, lw=1.6)
    axm.text(0.66, 0.30, "$y=x^2$", fontsize=9, ha="left")
    axm.set_xlim(0, 1); axm.set_ylim(0, 1)
    axm.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axm.set_yticklabels(["0", "", "0.5", "", "1"])
    axm.tick_params(labelbottom=False, labelleft=True, labelsize=7.5)
    axm.text(0.02, 0.86, "$[0.8,0.9]\\to[0.64,0.81]$: width 0.17,\nstretched, so the density is thin",
             fontsize=7.4, va="bottom", color="#333333")
    axm.text(0.02, 0.335, "$[0.4,0.5]\\to[0.16,0.25]$:\nwidth 0.09",
             fontsize=7.4, va="center", color="#333333")
    axm.annotate("", xy=(0.26, 0.24), xytext=(0.26, 0.305),
                 arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.6))
    axm.annotate("$[0,0.1]\\to[0,0.01]$: width 0.01,\nsqueezed, so the density is tall",
                 xy=(0.015, 0.01), xytext=(0.02, 0.47), color=lm.CORAL, fontsize=7.4,
                 arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2, shrinkB=3,
                                 connectionstyle="arc3,rad=0.15"))
    # bottom: p_X, ten equal strips
    for i in range(10):
        axb.fill_between([edges[i], edges[i + 1]], 0, 1, color=cols[i], alpha=0.85, lw=0)
    axb.set_ylim(0, 1.3); axb.set_yticks([]); axb.set_xticks([0, 0.5, 1])
    axb.spines["left"].set_visible(False)
    axb.set_xlabel("$x$", labelpad=1)
    axb.text(1.02, 0.5, "$p_X(x)=1$", fontsize=8.5, ha="left", va="center")
    axb.invert_yaxis()
    # left: p_Y, drawn sideways, with the same ten strips
    ys = np.linspace(0.0025, 1, 400)
    for i in range(10):
        a, b = edges[i] ** 2, edges[i + 1] ** 2
        yy = np.linspace(max(a, 0.0025), b, 60)
        axl.fill_betweenx(yy, 0, 1 / (2 * np.sqrt(yy)), color=cols[i], alpha=0.85, lw=0)
    axl.plot(1 / (2 * np.sqrt(ys)), ys, color=lm.INK, lw=0.8)
    axl.set_xlim(0, 5); axl.invert_xaxis()
    axl.set_xticks([1, 3, 5])
    axl.set_xlabel("density of $Y$", labelpad=1, fontsize=8)
    axl.set_ylabel("$y$", labelpad=1)
    axl.text(4.9, 0.86, r"$p_Y(y)=\dfrac{1}{2\sqrt{y}}$", fontsize=8.5, ha="left", va="center")
    axl.spines["left"].set_visible(False); axl.spines["right"].set_visible(True)
    axl.yaxis.tick_right(); axl.yaxis.set_label_position("left")
    axl.tick_params(axis="y", labelright=False)
    lm.save(fig, __file__, "ch02_cov1d")


def fig_cov2d():
    Am = np.array([[1.5, 0.5], [0.25, 1.5]])
    det = np.linalg.det(Am)
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15))
    pts = rng.random((600, 2))
    g = np.linspace(0, 1, 6)
    for ax, M, title in [(axes[0], np.eye(2), "(a) $\\mathbf{x}$ uniform on the unit square\narea 1, density 1"),
                         (axes[1], Am, "(b) $\\mathbf{y}=\\mathbf{A}\\mathbf{x}$: area $|\\det\\mathbf{A}|=2.125$\ndensity $1/2.125\\approx 0.47$")]:
        for v in g:
            seg = np.array([[v, 0], [v, 1]]) @ M.T; ax.plot(seg[:, 0], seg[:, 1], color="#BBBBBB", lw=0.5)
            seg = np.array([[0, v], [1, v]]) @ M.T; ax.plot(seg[:, 0], seg[:, 1], color="#BBBBBB", lw=0.5)
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) @ M.T
        ax.add_patch(Polygon(sq, closed=True, fill=True, fc=A, alpha=0.07 if M is Am else 0.14,
                             ec=A, lw=1.2))
        # one highlighted little cell
        cell = np.array([[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]) @ M.T
        ax.add_patch(Polygon(cell, closed=True, fc=lm.CORAL, alpha=0.35, ec=lm.CORAL, lw=0.8))
        P = pts @ M.T
        ax.scatter(P[:, 0], P[:, 1], s=1.3, color=A, lw=0, alpha=0.8)
        ax.set_aspect("equal"); ax.set_xlim(-0.1, 2.1); ax.set_ylim(-0.1, 1.85)
        ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1])
        ax.set_title(title, fontsize=8.2, loc="left")
    fig.tight_layout(w_pad=1.0)
    print("det", det)
    lm.save(fig, __file__, "ch02_cov2d")


if __name__ == "__main__":
    fig_hist(); fig_pdf_cdf(); fig_cov1d(); fig_cov2d()
