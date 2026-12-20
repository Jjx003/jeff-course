"""Chapter 4: the one-dimensional Gaussian.
Figures: ch04_galton (a simulated Galton board), ch04_logparabola (log of a
Gaussian is a parabola), ch04_polar (the polar-coordinates trick behind
sqrt(2 pi)), ch04_family (location/scale family and the 68-95-99.7 rule),
ch04_tails (Gaussian tails versus Chebyshev and a Laplace distribution)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(4)


def npdf(x, mu=0.0, s=1.0):
    return np.exp(-(x - mu) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)


# ------------------------------------------------------------------ Galton
def fig_galton():
    n_rows, n_balls = 12, 3000
    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 3.55))
    peg_dy = 0.62
    # pegs
    for r in range(n_rows):
        xs = np.arange(r + 1) - r / 2
        ax.scatter(xs, -r * peg_dy * np.ones_like(xs), s=9, color="#9AA0A8", zorder=3, lw=0)
    # simulate all balls
    steps = rng.integers(0, 2, size=(n_balls, n_rows))
    finals = steps.sum(1)
    # three highlighted paths
    cols = [lm.CORAL, lm.BLUE, lm.PURPLE]
    base = -(n_rows) * peg_dy - 3.6
    counts = np.bincount(finals, minlength=n_rows + 1)
    scale = 3.1 / counts.max()
    picks = [int(np.flatnonzero(finals == t)[0]) for t in (3, 7, 9)]
    for c, i in zip(cols, picks):
        x = 0.0
        px, py = [0.0], [0.55]
        for r in range(n_rows):
            px.append(x); py.append(-r * peg_dy + 0.12)
            x += 0.5 if steps[i, r] else -0.5
        px.append(x); py.append(-(n_rows) * peg_dy + 0.05)
        px.append(x); py.append(base + counts[finals[i]] * scale + 0.25)
        ax.plot(px, py, color=c, lw=1.1, alpha=0.95, zorder=4)
        ax.scatter([px[-1]], [py[-1]], s=16, color=c, zorder=7, lw=0)
    # bins with bars
    centers = np.arange(n_rows + 1) - n_rows / 2
    for c_, k in zip(centers, counts):
        ax.add_patch(plt.Rectangle((c_ - 0.42, base), 0.84, k * scale, color=A, alpha=0.55, lw=0))
    for e in np.arange(n_rows + 2) - n_rows / 2 - 0.5:
        ax.plot([e, e], [base, base + 3.3], color="#C9CDD2", lw=0.6, zorder=1)
    ax.plot([-n_rows / 2 - 0.5, n_rows / 2 + 0.5], [base, base], color="#777777", lw=0.8)
    xs = np.linspace(-n_rows / 2 - 0.5, n_rows / 2 + 0.5, 400)
    bell = n_balls * npdf(xs, 0, np.sqrt(n_rows / 4))
    ax.plot(xs, base + bell * scale, color=lm.CORAL, lw=1.5, zorder=6)
    # labels
    ax.text(0, 1.2, "drop a ball here", ha="center", fontsize=8, color="#555555")
    ax.annotate("", xy=(0, 0.45), xytext=(0, 1.12),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.8))
    ax.text(4.6, -2.0, "at every peg the ball\ngoes left or right,\n50\u201350", fontsize=8,
            color="#555555", ha="left", va="center")
    ax.text(-7.4, base + 1.9, f"{n_balls:,}\nballs", fontsize=8, color=A, ha="center")
    lm.annotate(ax, "bell curve with\nmean 0, variance 3", xy=(1.9, base + n_balls * npdf(1.9, 0, np.sqrt(3)) * scale),
                xytext=(3.9, base + 3.0), color=lm.CORAL)
    ax.text(0, base - 0.45, "final position = (number of rights) \u2212 6", ha="center", va="top",
            fontsize=8, color="#555555")
    ax.set_xlim(-8.2, 8.2); ax.set_ylim(base - 1.0, 1.55)
    ax.set_aspect("equal"); ax.axis("off")
    lm.save(fig, __file__, "ch04_galton")


# ------------------------------------------------------- log is a parabola
def fig_logparabola():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95))
    xs = np.linspace(-4, 4, 500)
    sig = [(0.6, lm.CORAL), (1.0, A), (1.7, lm.BLUE)]
    ax = axes[0]
    for s, c in sig:
        ax.plot(xs, -xs ** 2 / (2 * s * s), color=c, lw=1.5)
    ax.set_ylim(-5.2, 0.6); ax.set_xlim(-4, 4)
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    ax.set_xlabel("$x$"); ax.set_ylabel(r"$-x^2/(2\sigma^2)$")
    ax.set_title("(a) an upside-down parabola", loc="left", fontsize=8.5)
    ax.text(0, -4.55, r"$\sigma=0.6$", color=lm.CORAL, fontsize=8, ha="center", va="center")
    ax.text(3.05, -3.85, r"$\sigma=1$", color=A, fontsize=8, ha="left", va="center")
    ax.text(3.0, -1.0, r"$\sigma=1.7$", color=lm.BLUE, fontsize=8, ha="left", va="bottom")
    ax = axes[1]
    for s, c in sig:
        ax.plot(xs, np.exp(-xs ** 2 / (2 * s * s)), color=c, lw=1.5)
    ax.set_xlim(-4, 4); ax.set_ylim(0, 1.12)
    ax.set_xlabel("$x$"); ax.set_ylabel(r"$e^{-x^2/(2\sigma^2)}$")
    ax.set_title("(b) exponentiate: a bell", loc="left", fontsize=8.5)
    # inflection points of sigma=1
    e = np.exp(-0.5)
    ax.scatter([-1, 1], [e, e], color=A, s=14, zorder=5)
    lm.annotate(ax, "bends from\nconcave to convex\nat $x=\\pm\\sigma$", xy=(1.05, e), xytext=(1.9, 0.78), color=A)
    ax.set_yticks([0, 0.5, 1])
    fig.tight_layout(w_pad=1.6)
    lm.save(fig, __file__, "ch04_logparabola")


# ------------------------------------------------------------ polar trick
def fig_polar():
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.15))
    ax = fig.add_axes([-0.06, -0.08, 0.6, 1.16], projection="3d")
    g = np.linspace(-3, 3, 70)
    X, Y = np.meshgrid(g, g)
    Z = np.exp(-(X ** 2 + Y ** 2) / 2)
    cm = LinearSegmentedColormap.from_list("g", ["#EEF6F0", "#9CCFAE", A])
    ax.plot_surface(X, Y, Z, cmap=cm, rstride=1, cstride=1, lw=0, antialiased=True,
                    alpha=0.8, zorder=1)
    # ring at r between 1.0 and 1.15 drawn as a band of the surface
    th = np.linspace(0, 2 * np.pi, 200)
    for r in (1.0, 1.15):
        ax.plot(r * np.cos(th), r * np.sin(th), np.exp(-r * r / 2) + 0.01, color=lm.CORAL, lw=1.0, zorder=5)
        ax.plot(r * np.cos(th), r * np.sin(th), 0 * th, color=lm.CORAL, lw=0.8, alpha=0.8, zorder=5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel("$x$", labelpad=-12); ax.set_ylabel("$y$", labelpad=-12)
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((1, 1, 0.55))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False
        a.pane.set_edgecolor("#DDDDDD")
    ax.text2D(0.08, 0.92, "(a) $e^{-(x^2+y^2)/2}$, a thin ring", transform=ax.transAxes, fontsize=8.5)
    ax2 = fig.add_axes([0.62, 0.22, 0.37, 0.62])
    r = np.linspace(0, 4, 400)
    f = 2 * np.pi * r * np.exp(-r * r / 2)
    ax2.plot(r, f, color=A, lw=1.5)
    ax2.fill_between(r, 0, f, color=A, alpha=0.18, lw=0)
    m = (r >= 1.0) & (r <= 1.15)
    ax2.fill_between(r[m], 0, f[m], color=lm.CORAL, alpha=0.9, lw=0)
    ax2.text(2.35, 2.2, r"total area $=2\pi$", color=A, fontsize=8)
    lm.annotate(ax2, "one ring:\n" r"$2\pi r\,e^{-r^2/2}\,dr$", xy=(1.08, 2.0), xytext=(2.0, 3.6), color=lm.CORAL)
    ax2.set_xlabel("radius $r$"); ax2.set_xlim(0, 4); ax2.set_ylim(0, 4.6)
    ax2.set_yticks([0, 2, 4])
    ax2.set_title("(b) volume, ring by ring", loc="left", fontsize=8.5)
    lm.save(fig, __file__, "ch04_polar")


# ------------------------------------------------------------- the family
def fig_family():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                             gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    xs = np.linspace(-6, 6, 600)
    for mu, s, c, lab, xy in [(0, 1, A, r"$\mathcal{N}(0,1)$", (-0.6, 0.41)),
                              (2, 0.5, lm.CORAL, r"$\mathcal{N}(2,\,0.5^2)$", (2.55, 0.73)),
                              (-1.5, 2, lm.BLUE, r"$\mathcal{N}(-1.5,\,2^2)$", (-5.9, 0.15))]:
        ax.plot(xs, npdf(xs, mu, s), color=c, lw=1.5)
        ax.text(*xy, lab, color=c, fontsize=8, ha="left")
    ax.set_xlim(-6, 6); ax.set_ylim(0, 0.88)
    ax.set_xlabel("$x$"); ax.set_ylabel("density")
    ax.set_title(r"(a) $\mu$ slides it, $\sigma$ stretches it", loc="left", fontsize=8.5)
    ax = axes[1]
    xs = np.linspace(-3.8, 3.8, 600)
    shades = [(3, 0.18), (2, 0.32), (1, 0.55)]
    for k, al in shades:
        m = np.abs(xs) <= k
        ax.fill_between(xs[m], 0, npdf(xs[m]), color=A, alpha=al, lw=0)
    ax.plot(xs, npdf(xs), color=A, lw=1.5)
    for k, pct, y in [(1, "68.3%", 0.465), (2, "95.4%", 0.555), (3, "99.7%", 0.645)]:
        ax.annotate("", xy=(-k, y), xytext=(k, y),
                    arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=0.7, shrinkA=0, shrinkB=0))
        ax.text(0, y + 0.008, pct, ha="center", va="bottom", fontsize=8, color="#333333",
                bbox=dict(fc="white", ec="none", pad=0.6))
        for sgn in (-1, 1):
            ax.plot([sgn * k, sgn * k], [0, y], color="#AAAAAA", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels([r"$\mu-3\sigma$", r"$\mu-2\sigma$", r"$\mu-\sigma$", r"$\mu$", r"$\mu+\sigma$", r"$\mu+2\sigma$", r"$\mu+3\sigma$"],
                       fontsize=7.5)
    ax.set_xlim(-3.8, 3.8); ax.set_ylim(0, 0.72); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("(b) the 68\u201395\u201399.7 rule", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch04_family")


# -------------------------------------------------------------- the tails
def fig_tails():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25))
    b = 1 / np.sqrt(2)  # Laplace scale with variance 1
    ax = axes[0]
    xs = np.linspace(-4.5, 4.5, 800)
    ax.plot(xs, npdf(xs), color=A, lw=1.6)
    ax.plot(xs, np.exp(-np.abs(xs) / b) / (2 * b), color=lm.CORAL, lw=1.4)
    ax.text(1.0, 0.42, "Gaussian", color=A, fontsize=8)
    ax.text(0.33, 0.62, "Laplace", color=lm.CORAL, fontsize=8)
    ax.set_xlim(-4.5, 4.5); ax.set_ylim(0, 0.75)
    ax.set_xlabel("$x$"); ax.set_ylabel("density")
    ax.set_title("(a) two densities, both mean 0, variance 1", loc="left", fontsize=8.5)
    ax = axes[1]
    k = np.linspace(0.5, 6, 300)
    ax.semilogy(k, 2 * stats.norm.sf(k), color=A, lw=1.6)
    ax.semilogy(k, np.exp(-k / b), color=lm.CORAL, lw=1.4)
    kc = k[k >= 1]
    ax.semilogy(kc, 1 / kc ** 2, color=lm.GRAY, lw=1.3, ls=(0, (4, 2)))
    ax.text(4.3, 0.075, r"Chebyshev bound $1/k^2$", color="#666666", fontsize=8)
    ax.text(4.0, 2.0e-4, "Laplace", color=lm.CORAL, fontsize=8)
    ax.text(4.75, 2.5e-5, "Gaussian", color=A, fontsize=8)
    for kk in (3, 5):
        p = 2 * stats.norm.sf(kk)
        ax.scatter([kk], [p], color=A, s=12, zorder=5)
    lm.annotate(ax, "$k=3$: 0.27%", xy=(3, 2 * stats.norm.sf(3)), xytext=(0.7, 3e-5), color=A)
    lm.annotate(ax, "$k=5$: about\n1 in 1.7 million", xy=(5, 2 * stats.norm.sf(5)), xytext=(2.3, 4e-9), color=A)
    ax.set_ylim(1e-9, 2); ax.set_xlim(0.5, 6.6)
    ax.set_xlabel("$k$ (standard deviations)")
    ax.set_ylabel(r"$P(|X-\mu|\geq k\sigma)$")
    ax.set_title("(b) tail probabilities, log scale", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2.0)
    lm.save(fig, __file__, "ch04_tails")


if __name__ == "__main__":
    fig_galton()
    fig_logparabola()
    fig_polar()
    fig_family()
    fig_tails()
