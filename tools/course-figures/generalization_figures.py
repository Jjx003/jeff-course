#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the figures for the Generalization course.

Run with:

    uv run tools/course-figures/generalization_figures.py

Figures are written as SVG into `static/courses/generalization/`.

This course is unusually equation-heavy, and most of its equations are about
*shapes* — a distribution spreading thin, a margin shrinking like one over root
n, a basin growing faster than a point. Those are the things a picture can
carry and prose cannot, so every figure here is either a computed plot or a
block diagram, never a decoration.

Where a figure illustrates a number the course states, it recomputes that
number from the same recipe the corresponding module uses, so the figure and
the text cannot drift apart. The double-descent and effective-dimension
figures share their data generator with the module 7 lab verbatim.

Diagrams are checked mechanically as they are written, and any failure prints
to stdout: a label wider than its own box, a label overlapping another label or
a box it does not belong to, a label past the edge of the canvas, and a caption
longer than the band reserved for it.

Set FIG_PREVIEW_DIR to also write PNGs somewhere scratch while iterating.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "generalization"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFTGREY = "#94a3b8"
VIOLET = "#4a2b7a"
VIOLET_FILL = "#f2eff8"
TEAL = "#0f766e"
TEAL_FILL = "#ecf5f4"
AMBER = "#b45309"
AMBER_FILL = "#fdf4e7"
RED = "#dc2626"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom",
             linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# 1. Soft versus restriction biases  (modules 1 and 2)
# --------------------------------------------------------------------------


def fig_soft_vs_hard() -> None:
    """The same hypothesis space, organized three ways.

    The three panels share one point cloud and one truth marker on purpose.
    The claim the modules make is that these are three *treatments* of the
    same set of functions, not three different sets, and drawing three
    unrelated clouds would quietly undercut it.
    """
    rng = np.random.default_rng(7)

    # A point cloud filling the large space. Rejection-sample so the points
    # are uniform over the ellipse rather than bunched at its centre.
    pts = []
    while len(pts) < 34:
        p = rng.uniform(-1, 1, size=2) * np.array([1.95, 1.35])
        if (p[0] / 1.95) ** 2 + (p[1] / 1.35) ** 2 <= 0.93:
            pts.append(p)
    pts = np.array(pts)

    # "Simple" functions sit near this point; the graded panel prefers them.
    simple = np.array([-0.85, 0.15])
    truth = np.array([0.95, -0.55])

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 4.1))

    def frame(ax, title):
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.35, 2.35)
        ax.set_aspect("equal")
        ax.axis("off")
        # Inside the axes rather than set_title: an equal-aspect axes is
        # resized to satisfy the aspect after layout, and anything drawn
        # outside the data limits can end up cropped when that happens.
        ax.text(0, 2.28, title, ha="center", va="top", fontsize=10.5, color=INK)

    def big_ellipse(**kw):
        return mpatches.Ellipse((0, 0), 3.9, 2.7, **kw)

    def star(ax):
        ax.plot(*truth, marker="*", markersize=15, color=RED,
                markeredgecolor="white", markeredgewidth=0.8, zorder=6)

    # -- Panel 1: large, flat ---------------------------------------------
    ax = axes[0]
    frame(ax, "Large space, no preference")
    ax.add_patch(big_ellipse(facecolor=VIOLET_FILL, edgecolor=VIOLET,
                             linewidth=1.2, zorder=1))
    ax.scatter(pts[:, 0], pts[:, 1], s=26, facecolor="white",
               edgecolor=VIOLET, linewidth=1.0, zorder=4)
    star(ax)
    ax.text(0, -1.62, "every solution equally likely\ntraining returns an arbitrary one",
            ha="center", va="top", fontsize=9, color=MUTED, linespacing=1.4)

    # -- Panel 2: large, graded -------------------------------------------
    ax = axes[1]
    frame(ax, "Large space, graded preference")
    gx, gy = np.meshgrid(np.linspace(-2.1, 2.1, 400), np.linspace(-1.5, 1.5, 400))
    dens = np.exp(-(((gx - simple[0]) / 1.15) ** 2 + ((gy - simple[1]) / 0.95) ** 2))
    clip = big_ellipse(facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    im = ax.imshow(dens, extent=(-2.1, 2.1, -1.5, 1.5), origin="lower",
                   cmap="Purples", vmin=-0.55, vmax=1.35, zorder=1,
                   interpolation="bilinear")
    im.set_clip_path(clip)
    cs = ax.contour(gx, gy, dens, levels=[0.25, 0.5, 0.8], colors=[VIOLET],
                    linewidths=0.7, alpha=0.55, zorder=2)
    cs.set_clip_path(clip)  # ContourSet is itself an artist in matplotlib 3.10+
    ax.add_patch(big_ellipse(facecolor="none", edgecolor=VIOLET, linewidth=1.2,
                             zorder=3))
    # Point weight follows the same density, so the shading and the markers
    # are two readings of one prior rather than two independent drawings.
    w = np.exp(-(((pts[:, 0] - simple[0]) / 1.15) ** 2
                 + ((pts[:, 1] - simple[1]) / 0.95) ** 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=14 + 44 * w, facecolor="white",
               edgecolor=VIOLET, linewidth=1.0, zorder=4)
    star(ax)
    ax.text(0, -1.62, "same functions available, some cheaper\nthe data can still pull you to the edge",
            ha="center", va="top", fontsize=9, color=MUTED, linespacing=1.4)

    # -- Panel 3: small ----------------------------------------------------
    ax = axes[2]
    frame(ax, "Small, restricted space")
    ax.add_patch(big_ellipse(facecolor="none", edgecolor=SOFTGREY,
                             linewidth=1.0, linestyle=(0, (5, 3)), zorder=1))
    small = mpatches.Ellipse(simple, 2.0, 1.5, facecolor=TEAL_FILL,
                             edgecolor=TEAL, linewidth=1.2, zorder=2)
    ax.add_patch(small)
    inside = (((pts[:, 0] - simple[0]) / 1.0) ** 2
              + ((pts[:, 1] - simple[1]) / 0.75) ** 2) <= 1.0
    ax.scatter(pts[inside, 0], pts[inside, 1], s=26, facecolor="white",
               edgecolor=TEAL, linewidth=1.0, zorder=4)
    ax.scatter(pts[~inside, 0], pts[~inside, 1], s=20, facecolor="none",
               edgecolor=SOFTGREY, linewidth=0.8, zorder=3)
    star(ax)
    ax.annotate("the truth, now\nunreachable", xy=truth, xytext=(2.38, 1.35),
                ha="right", va="center", fontsize=9, color=RED, linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=0.9,
                                shrinkA=2, shrinkB=6))
    ax.text(0, -1.62, "cannot overfit, cannot recover\nwhat the restriction ruled out",
            ha="center", va="top", fontsize=9, color=MUTED, linespacing=1.4)

    _finish(
        fig, "soft-vs-hard-bias.svg",
        "Three ways to organize one hypothesis space. The point cloud and the red star (the true\n"
        "function) are identical in all three panels — only the treatment changes. Shrinking the\n"
        "space removes bad solutions and the true one together; grading it leaves everything\n"
        "reachable while making the simple region cheap. The middle panel is the only one that is\n"
        "both safe when the data is ordinary and correct when it is not.",
    )


# --------------------------------------------------------------------------
# 2. The marginal likelihood as a distribution over datasets  (module 2)
# --------------------------------------------------------------------------


def fig_occam_evidence() -> None:
    """Three models spending one unit of probability mass over datasets."""
    x = np.linspace(0, 6, 1400)

    def gauss(mu, sd):
        return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

    # Each curve integrates to 1 by construction: that conservation law is the
    # entire argument of the module, so it has to be exact in the drawing too.
    rigid = gauss(1.05, 0.30)
    middle = gauss(1.95, 0.75)
    flexible = gauss(2.9, 2.30)
    observed = 1.95

    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for curve, colour, fill, name in (
        (rigid, TEAL, TEAL_FILL, "rigid model"),
        (middle, VIOLET, VIOLET_FILL, "just flexible enough"),
        (flexible, AMBER, AMBER_FILL, "very flexible model"),
    ):
        ax.fill_between(x, curve, color=fill, alpha=0.75, zorder=1)
        ax.plot(x, curve, color=colour, linewidth=2.0, zorder=3, label=name)

    ax.axvline(observed, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=4)
    ax.text(observed + 0.07, 1.31, "the dataset\nyou actually have", fontsize=9,
            color=INK, va="top", linespacing=1.4)

    heights = []
    for curve, colour in ((rigid, TEAL), (middle, VIOLET), (flexible, AMBER)):
        h = float(np.interp(observed, x, curve))
        heights.append(h)
        ax.plot([observed], [h], marker="o", markersize=6, color=colour,
                markeredgecolor="white", markeredgewidth=1.0, zorder=5)

    ax.annotate(f"{heights[1]:.2f}", xy=(observed, heights[1]),
                xytext=(observed + 0.55, heights[1] + 0.02), fontsize=9.5,
                color=VIOLET)
    ax.annotate(f"{heights[2]:.2f}", xy=(observed, heights[2]),
                xytext=(observed + 1.05, heights[2] + 0.09), fontsize=9.5,
                color=AMBER,
                arrowprops=dict(arrowstyle="->", color=AMBER, linewidth=0.8,
                                shrinkA=1, shrinkB=3))
    ax.annotate(f"{heights[0]:.3f}", xy=(observed, heights[0]),
                xytext=(observed + 0.50, 0.055), fontsize=9.5,
                color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, linewidth=0.8,
                                shrinkA=1, shrinkB=3))

    ax.set_xlabel("all possible datasets, ordered by complexity  " + "→")
    # Plain italic D and M: \mathcal maps to private-use glyphs in matplotlib's
    # mathtext fonts, which a browser cannot draw when SVG text stays text.
    ax.set_ylabel(r"$p(D \mid M)$")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1.45)
    ax.set_xticks([])
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.text(5.92, 0.86, "each curve encloses\nexactly area 1", fontsize=9,
            color=MUTED, va="top", ha="right", linespacing=1.4, style="italic")

    ratio = heights[1] / heights[2]
    _finish(
        fig, "occam-evidence.svg",
        "Occam's razor as arithmetic rather than aesthetics. Every model has one unit of\n"
        "probability to spread over all datasets it could produce, so widening the set it can\n"
        f"explain necessarily thins the mass on any particular one. Here the middle model is {ratio:.1f}x\n"
        "more probable on the observed data than the flexible one, purely because the flexible\n"
        "model also reserved mass for datasets that did not occur. Nobody added a penalty term.",
    )


# --------------------------------------------------------------------------
# 3. Why flat solutions win on volume  (module 6)
# --------------------------------------------------------------------------


def fig_volume_of_flat() -> None:
    """A sharp basin and a flat one, and what happens as dimensions are added."""
    s_sharp, s_flat = 0.45, 1.35
    ratio = s_flat / s_sharp

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9),
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})

    # -- Left: the two basins in two dimensions ----------------------------
    g = np.linspace(-3.2, 3.2, 600)
    gx, gy = np.meshgrid(g, g)
    c_sharp, c_flat = np.array([-1.55, 0.0]), np.array([1.55, 0.0])
    l_sharp = (((gx - c_sharp[0]) ** 2 + (gy - c_sharp[1]) ** 2) / s_sharp ** 2)
    l_flat = (((gx - c_flat[0]) ** 2 + (gy - c_flat[1]) ** 2) / s_flat ** 2)
    loss = np.minimum(l_sharp, l_flat)

    # Rings rather than a filled field: a contourf covers the panel in a
    # rectangle of colour, and the thing being compared here is the size of
    # two regions, which a rectangle of background actively works against.
    ax1.contour(gx, gy, loss, levels=[0.3, 0.6, 1.8, 3.2],
                colors=[SOFTGREY], linewidths=0.7, alpha=0.7, zorder=1)
    ax1.contour(gx, gy, loss, levels=[1.0], colors=[VIOLET], linewidths=1.8,
                zorder=3)
    ax1.add_patch(mpatches.Circle(c_sharp, s_sharp, facecolor=VIOLET,
                                  alpha=0.20, edgecolor="none", zorder=2))
    ax1.add_patch(mpatches.Circle(c_flat, s_flat, facecolor=VIOLET, alpha=0.20,
                                  edgecolor="none", zorder=2))
    for c, s, name in ((c_sharp, s_sharp, "sharp"), (c_flat, s_flat, "flat")):
        ax1.annotate("", xy=(c[0] + s, 0), xytext=(c[0] - s, 0),
                     arrowprops=dict(arrowstyle="<->", color=INK, linewidth=0.9,
                                     shrinkA=0, shrinkB=0))
        ax1.text(c[0], -s - 0.30, f"{name}\nwidth {2 * s:.1f}", ha="center",
                 va="top", fontsize=9, color=INK, linespacing=1.35)
    ax1.set_xlim(-3.2, 3.2)
    ax1.set_ylim(-3.2, 3.9)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.text(0, 3.85, "Two basins of equal depth, $d = 2$", ha="center",
             va="top", fontsize=10.5, color=INK)
    ax1.text(0, 3.30, f"low-loss area: {ratio ** 2:.0f}x larger for the flat one",
             ha="center", va="top", fontsize=9, color=MUTED, style="italic")

    # -- Right: the ratio compounds with dimension -------------------------
    d = np.arange(1, 61)
    ax2.semilogy(d, ratio ** d, color=VIOLET, linewidth=2.2,
                 label=f"width ratio {ratio:.1f}")
    ax2.semilogy(d, 1.2 ** d, color=TEAL, linewidth=2.2,
                 label="width ratio 1.2")
    ax2.axhline(1.0, color=SOFTGREY, linewidth=1.0, linestyle=(0, (4, 3)))
    ax2.set_xlabel("number of parameters $d$")
    ax2.set_ylabel("flat volume / sharp volume", fontsize=10)
    ax2.set_xlim(1, 60)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax2.set_title("Ratio of low-loss volumes", fontsize=10.5, pad=6)
    ax2.annotate(f"{ratio ** 30:.0e} at $d = 30$", xy=(30, ratio ** 30),
                 xytext=(36, 1e8), fontsize=9, color=VIOLET,
                 arrowprops=dict(arrowstyle="->", color=VIOLET, linewidth=0.8,
                                 shrinkA=1, shrinkB=4))

    _finish(
        fig, "volume-of-flat-solutions.svg",
        "Adding a parameter adds a direction of extent to a basin, so its volume is multiplied by\n"
        "its width along that direction. A sharp minimum is multiplied by a small number and a flat\n"
        f"one by a large number, and the gap compounds: even a 20% width advantage becomes a\n"
        f"factor of {1.2 ** 60:,.0f} by sixty parameters. Real landscapes are not products of independent\n"
        "directions, so read this as the mechanism behind the measurements, not as a proof.",
    )


# --------------------------------------------------------------------------
# 4. What a held-out measurement is worth  (module 3)
# --------------------------------------------------------------------------


def fig_hoeffding_margin() -> None:
    """The 95% Hoeffding margin against sample size, and the cost of comparing."""
    n = np.logspace(2, 5.3, 400)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))

    for k, colour, style in ((1, VIOLET, "-"), (10, TEAL, "-"), (100, AMBER, "-")):
        margin = np.sqrt(np.log(k / 0.05) / (2 * n)) * 100
        label = "one model" if k == 1 else f"{k} models compared"
        ax.loglog(n, margin, color=colour, linewidth=2.2, linestyle=style,
                  label=label)

    # The last anchor sits near the bottom of the axes, so its label goes
    # above the line instead of below it.
    anchors = [(1_000, "3.9", 0.62), (10_000, "1.2", 0.62), (100_000, "0.4", 1.75)]
    for nn, txt, drop in anchors:
        m = np.sqrt(np.log(1 / 0.05) / (2 * nn)) * 100
        ax.plot([nn], [m], marker="o", markersize=6, color=VIOLET,
                markeredgecolor="white", markeredgewidth=1.0, zorder=5)
        ax.annotate(f"{txt} pts", xy=(nn, m), xytext=(nn * 0.92, m * drop),
                    fontsize=9, color=VIOLET, ha="center")

    ax.set_xlabel("held-out examples $n$")
    ax.set_ylabel("95% margin (percentage points)")
    ax.set_xlim(100, 2e5)
    ax.set_ylim(0.25, 25)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])

    cost = np.sqrt(np.log(100 / 0.05)) / np.sqrt(np.log(1 / 0.05))
    _finish(
        fig, "hoeffding-margin.svg",
        "Both axes are logarithmic, so the slope of these lines is the exponent: the margin falls\n"
        "like one over root n, which is why halving an error bar costs four times the data. The\n"
        f"three lines are barely apart — comparing a hundred models instead of one widens the\n"
        f"margin by only {cost:.2f}x, because the number of comparisons enters through a logarithm.\n"
        "Selection is cheap; measurement is expensive.",
    )


# --------------------------------------------------------------------------
# 5. Double descent, from the module 7 recipe  (module 1)
# --------------------------------------------------------------------------


N_TRAIN = 100
N_TEST = 2000
ALPHA = 1e-3
SEEDS = 20
BASE_SEED = 1000


def _make_data(n: int, d: int, rng):
    """Targets y, and d features each equal to y plus independent noise.

    Identical to the module 7 lab, so the figure and the lab output agree.
    """
    y = rng.standard_normal(n)
    X = y[:, None] + rng.standard_normal((n, d))
    return X, y


def _sweep(dims):
    test, norm, eff = [], [], []
    for d in dims:
        t = w_n = e = 0.0
        for s in range(SEEDS):
            rng = np.random.default_rng(BASE_SEED + s)
            X, y = _make_data(N_TRAIN, d, rng)
            X_test, y_test = _make_data(N_TEST, d, rng)
            w = np.linalg.pinv(X) @ y
            t += float(np.mean((X_test @ w - y_test) ** 2))
            w_n += float(np.linalg.norm(w))
            lam = np.linalg.eigvalsh(X.T @ X)
            e += float(np.sum(lam / (lam + ALPHA)))
        test.append(t / SEEDS)
        norm.append(w_n / SEEDS)
        eff.append(e / SEEDS)
    return np.array(test), np.array(norm), np.array(eff)


def fig_double_descent() -> None:
    """Test error against parameter count, with what changes after the peak."""
    dims = np.array([1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 65, 80, 90, 95, 98,
                     100, 103, 108, 115, 125, 140, 160, 200, 250, 300, 400, 500])
    test, norm, eff = _sweep(dims)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1.0]})

    ax1.loglog(dims, test, color=VIOLET, linewidth=2.2, marker="o",
               markersize=3.5)
    ax1.axvline(N_TRAIN, color=RED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax1.set_ylabel("test MSE")

    classical = min((v, d) for v, d in zip(test, dims) if d < N_TRAIN)
    peak = max(zip(test, dims))
    modern = min((v, d) for v, d in zip(test, dims) if d > N_TRAIN)
    ax1.set_ylim(0.0014, 40)
    ax1.annotate(f"peak {peak[0]:.1f}\nat $d = n$", xy=(peak[1], peak[0]),
                 xytext=(7.0, 2.4), fontsize=9, color=RED,
                 linespacing=1.4,
                 arrowprops=dict(arrowstyle="->", color=RED, linewidth=0.9,
                                 shrinkA=1, shrinkB=4))
    ax1.annotate(f"classical best\n{classical[0]:.3f} at $d = {classical[1]}$",
                 xy=(classical[1], classical[0]),
                 xytext=(1.15, 0.036), fontsize=9, ha="left",
                 color=MUTED, linespacing=1.4,
                 arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.8,
                                 shrinkA=1, shrinkB=4))
    ax1.annotate(f"{classical[0] / modern[0]:.1f}x better\nthan that, at $d = {modern[1]}$",
                 xy=(modern[1], modern[0]),
                 xytext=(1.15, 0.0021), fontsize=9, ha="left",
                 color=VIOLET, linespacing=1.4,
                 arrowprops=dict(arrowstyle="->", color=VIOLET, linewidth=0.8,
                                 shrinkA=1, shrinkB=4))
    ax1.set_title("Test error against parameter count, $n = 100$ training points",
                  fontsize=10.5, pad=6)

    ax2.semilogx(dims, eff, color=TEAL, linewidth=2.2, label=r"effective dimension $N_{\mathrm{eff}}$")
    ax2.semilogx(dims, dims, color=SOFTGREY, linewidth=1.2,
                 linestyle=(0, (4, 3)), label="parameter count $d$")
    ax2.axvline(N_TRAIN, color=RED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax2.set_xlabel("parameters $d$")
    ax2.set_ylabel("dimensions")
    ax2.set_ylim(0, 160)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper left")

    ax3 = ax2.twinx()
    ax3.semilogx(dims, norm, color=AMBER, linewidth=2.0)
    ax3.set_ylabel(r"$\|w\|$", color=AMBER, rotation=0, labelpad=16,
                   va="center")
    ax3.tick_params(axis="y", colors=AMBER)
    ax3.grid(False)

    _finish(
        fig, "double-descent.svg",
        "The same least-squares fit at every point on this curve; only the number of features\n"
        "changes. Test error rises to a spike exactly where the parameter count meets the number\n"
        "of training points, then falls past its classical best. The lower panel says why the\n"
        "second half is not a paradox: past the threshold the effective dimension is pinned at n\n"
        "and the solution norm is falling, so the model is getting simpler while getting bigger.",
    )


# --------------------------------------------------------------------------
# 6. Effective dimension read off a spectrum  (module 6)
# --------------------------------------------------------------------------


def fig_effective_dimension() -> None:
    """A real spectrum, the soft count applied to it, and where it saturates."""
    rng = np.random.default_rng(BASE_SEED)
    d = 500
    X, _ = _make_data(N_TRAIN, d, rng)
    lam = np.sort(np.linalg.eigvalsh(X.T @ X))[::-1]
    lam = np.clip(lam, 1e-14, None)
    weight = lam / (lam + ALPHA)
    idx = np.arange(1, d + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.7))

    ax1.semilogy(idx, lam, color=VIOLET, linewidth=1.8)
    ax1.axhline(ALPHA, color=AMBER, linewidth=1.4, linestyle=(0, (4, 3)))
    ax1.text(250, ALPHA * 4.5, r"$\alpha = 10^{-3}$", color=AMBER, fontsize=9.5)
    ax1.axvline(N_TRAIN, color=SOFTGREY, linewidth=1.0, linestyle=(0, (3, 3)))
    ax1.text(N_TRAIN + 12, 1e-11, f"$n = {N_TRAIN}$", color=MUTED, fontsize=9.5)
    ax1.set_xlabel("eigenvalue index")
    ax1.set_ylabel(r"$\lambda_i$")
    ax1.set_title(f"Spectrum of $X^{{\\top}}X$,  $d = {d}$", fontsize=10.5, pad=6)
    ax1.set_xlim(0, d)

    ax2.plot(idx, np.cumsum(weight), color=TEAL, linewidth=2.2,
             label=r"running $\sum \lambda_i / (\lambda_i + \alpha)$")
    ax2.plot(idx, idx, color=SOFTGREY, linewidth=1.2, linestyle=(0, (4, 3)),
             label="counting every direction")
    ax2.axhline(N_TRAIN, color=SOFTGREY, linewidth=0.9, linestyle=(0, (2, 3)))
    ax2.set_xlabel("eigenvalue index")
    ax2.set_ylabel("dimensions counted")
    ax2.set_xlim(0, d)
    ax2.set_ylim(0, 260)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.set_title("The soft count stops; the hard count does not",
                  fontsize=10.5, pad=6)
    ax2.annotate(f"$N_{{\\mathrm{{eff}}}} = {weight.sum():.2f}$",
                 xy=(d, weight.sum()), xytext=(300, 150), fontsize=10,
                 color=TEAL,
                 arrowprops=dict(arrowstyle="->", color=TEAL, linewidth=0.9,
                                 shrinkA=1, shrinkB=4))

    _finish(
        fig, "effective-dimension-spectrum.svg",
        "Five hundred parameters, one hundred training points. The spectrum falls off a cliff at\n"
        "the hundredth eigenvalue, because a hundred points cannot constrain more than a hundred\n"
        "directions — everything below it is floating-point noise around zero, so the shape of\n"
        "that tail means nothing. Weighting each direction by lambda/(lambda+alpha) counts only\n"
        "the ones the data pinned down, so the count saturates at 100 however many are added.",
    )


# --------------------------------------------------------------------------
# 7. What a paired analysis buys, and what noise takes back  (module 8)
# --------------------------------------------------------------------------


N_EVAL = 800
PA_EVAL, PB_EVAL = 0.884, 0.871
GAP = PA_EVAL - PB_EVAL
Z95 = 1.959964


def fig_paired_vs_unpaired() -> None:
    """The 95% margin on a model comparison, against the disagreement rate."""
    dis = np.linspace(GAP, 0.35, 500)
    margin_pa = Z95 * np.sqrt(dis - GAP**2) / np.sqrt(N_EVAL) * 100
    margin_un = Z95 * np.sqrt(PA_EVAL * (1 - PA_EVAL) / N_EVAL
                              + PB_EVAL * (1 - PB_EVAL) / N_EVAL) * 100
    break_even = (GAP * np.sqrt(N_EVAL) / Z95) ** 2 + GAP**2

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.axhspan(0, GAP * 100, color=TEAL_FILL, zorder=0)
    ax.plot(dis * 100, margin_pa, color=VIOLET, linewidth=2.4,
            label="paired: uses the per-question differences")
    ax.axhline(margin_un, color=AMBER, linewidth=2.2, linestyle=(0, (5, 3)),
               label="unpaired: treats the two scores separately")
    ax.axhline(GAP * 100, color=TEAL, linewidth=1.6)
    ax.text(34.2, GAP * 100 + 0.12, "the gap being measured (1.3 pts)",
            ha="right", va="bottom", fontsize=9, color=TEAL)
    ax.text(34.2, margin_un + 0.12, f"unpaired, {margin_un:.2f} pts",
            ha="right", va="bottom", fontsize=9, color=AMBER)

    ax.plot([break_even * 100], [GAP * 100], marker="o", markersize=7,
            color=VIOLET, markeredgecolor="white", markeredgewidth=1.2, zorder=6)
    ax.annotate(f"break-even at {break_even:.1%}\n({break_even*N_EVAL:.0f} of 800 questions)",
                xy=(break_even * 100, GAP * 100), xytext=(9.5, 0.42),
                fontsize=9, color=VIOLET, linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=VIOLET, linewidth=0.9,
                                shrinkA=1, shrinkB=5))
    ax.text(1.9, 0.30, "the experiment\ncan call it", fontsize=9, color=TEAL,
            linespacing=1.4, style="italic")

    ax.set_xlabel("how often the two models disagree (% of questions)")
    ax.set_ylabel("95% margin on the gap (points)")
    ax.set_xlim(0, 35)
    ax.set_ylim(0, 4.2)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")

    _finish(
        fig, "paired-vs-unpaired.svg",
        "Two models at 88.4% and 87.1% on the same 800 questions. The unpaired margin is flat,\n"
        "because it only ever looks at the two accuracies. The paired margin depends on how often\n"
        "the models actually disagree — a quantity the unpaired analysis discards and almost\n"
        "nobody reports. Below a 3.5% disagreement rate the same reported numbers are a decisive\n"
        "result; above it they are a coin flip. Nothing about the models changed.",
    )


def fig_eval_noise_budget() -> None:
    """Judge attenuation on the left, the selection effect on the right."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))

    eps = np.linspace(0, 0.45, 300)
    p_true = 0.60
    ax1.plot(eps * 100, (p_true * (1 - 2 * eps) + eps) * 100, color=VIOLET,
             linewidth=2.4, label="measured win rate")
    ax1.axhline(p_true * 100, color=SOFTGREY, linewidth=1.2,
                linestyle=(0, (4, 3)))
    ax1.text(1.5, p_true * 100 + 0.35, "true win rate, 60%", fontsize=9,
             color=MUTED)
    ax1.axhline(50, color=SOFTGREY, linewidth=1.0)
    for e in (0.10, 0.20):
        ax1.plot([e * 100], [(p_true * (1 - 2 * e) + e) * 100], marker="o",
                 markersize=6, color=VIOLET, markeredgecolor="white",
                 markeredgewidth=1.0, zorder=5)
    ax1.annotate("80% judge agreement:\n60/40 measured as 56/44,\n2.8x the questions",
                 xy=(20, 56), xytext=(22.5, 59.3), fontsize=9, color=VIOLET,
                 va="top", linespacing=1.4,
                 arrowprops=dict(arrowstyle="->", color=VIOLET, linewidth=0.9,
                                 shrinkA=1, shrinkB=5))
    ax1.set_xlabel("judge error rate (%)")
    ax1.set_ylabel("measured win rate (%)")
    ax1.set_xlim(0, 45)
    ax1.set_ylim(49, 62)
    ax1.set_title("A noisy judge shrinks the effect", fontsize=10.5, pad=6)

    # Selection: best of k binomial evals that are all secretly identical.
    p_sel = 0.88
    rng = np.random.default_rng(11)
    ks = np.array([1, 2, 3, 5, 8, 12, 20, 35, 60, 100])
    inflate = [((rng.binomial(N_EVAL, p_sel, size=(20_000, int(k))) / N_EVAL
                 ).max(axis=1).mean() - p_sel) * 100 for k in ks]
    ax2.semilogx(ks, inflate, color=AMBER, linewidth=2.4, marker="o",
                 markersize=4, label="measured")
    ax2.semilogx(ks, np.sqrt(2 * np.log(ks))
                 * np.sqrt(p_sel * (1 - p_sel) / N_EVAL) * 100,
                 color=SOFTGREY, linewidth=1.4, linestyle=(0, (4, 3)),
                 label=r"$\sqrt{2\log k}$ rule")
    ax2.axhline(GAP * 100, color=TEAL, linewidth=1.6,
                label="the real effect you were hunting")
    ax2.set_xlabel("variants tried, $k$")
    ax2.set_ylabel("inflation of the winner (points)")
    ax2.set_ylim(0, 4.0)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.set_title("Picking the best of $k$ inflates it", fontsize=10.5, pad=6)

    _finish(
        fig, "eval-noise-budget.svg",
        "Two ways a number gets away from you. Left: a judge that flips a fraction of its verdicts\n"
        "multiplies your effect by (1 - 2 eps) while leaving the noise alone, so an 80%-agreement\n"
        "judge costs 2.8x the questions. Right: twenty prompt variants of identical true quality,\n"
        "and the best of them reports 2.1 points above the truth — larger than the real difference\n"
        "the eval was built to find. The first is correctable; the second needs a fresh eval set.",
    )


# --------------------------------------------------------------------------
# Block diagrams — the toolkit shared with the other course figure scripts.
# --------------------------------------------------------------------------

import diagramkit  # noqa: E402
from diagramkit import Diagram  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


def fig_bound_anatomy() -> None:
    """Every term in the countable hypothesis bound, and who controls it."""
    d = Diagram(100, caption_lines=5)

    # The three things that go under the square root, stacked on the left, and
    # the two accented boxes are the two an engineer can actually move.
    comp = d.box(24, 82, "C(h) log 2", sub="compressed size, in bits", w=42,
                 h=14, kind="alt")
    conf = d.box(24, 63, "log (1 / delta)", sub="3.0 at 95% confidence", w=42,
                 h=14, kind="inert")
    data = d.box(24, 44, "2n", sub="twice the training set size", w=42, h=14,
                 kind="inert")
    d.group([comp, conf, data], "everything inside the square root", above=True)

    root = d.box(75, 63, "square root of the sum\nover twice the data", w=44,
                 h=20, kind="warn")

    emp = d.box(24, 17, "training loss", sub="R-hat(h), what you measured",
                w=42, h=15, kind="key")
    total = d.box(75, 17, "bound on expected risk",
                  sub="R(h), what you actually wanted", w=44, h=17, kind="key")

    d.arrow(comp, root)
    d.arrow(conf, root)
    d.arrow(data, root)
    d.arrow(root, total)
    d.arrow(emp, total, label="plus")

    d.note(97, 89, "confidence and sample size are\nhanded to you; the description length\n"
                   "and the training loss are yours to move",
           ha="right", va="top", scale=0.80, italic=True)
    d.note(3, 3, "nothing here counts parameters, or counts hypotheses",
           ha="left", va="center", scale=0.80, italic=True)

    d.finish(
        "bound-anatomy.svg",
        "The countable hypothesis bound has four inputs, and only two are yours. Confidence enters\n"
        "through a logarithm, so demanding 99% instead of 95% barely moves the answer; the sample\n"
        "size enters through a square root, so more data helps slowly. The two terms worth working\n"
        "on are the training loss and the description length, and they pull against each other —\n"
        "which is the trade-off the whole subject is about, stated in bits rather than parameters.",
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_soft_vs_hard()
    fig_occam_evidence()
    fig_volume_of_flat()
    fig_hoeffding_margin()
    fig_double_descent()
    fig_effective_dimension()
    fig_paired_vs_unpaired()
    fig_eval_noise_budget()
    fig_bound_anatomy()
