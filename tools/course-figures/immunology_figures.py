#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Immunology course.

Run with:

    uv run tools/course-figures/immunology_figures.py

Figures are written as SVG into `static/courses/immunology/`. Set
FIG_PREVIEW_DIR to also write PNG previews there while iterating. The
photographs and micrographs in the same directory come from the sources listed
in that directory's ATTRIBUTION.md; this script does not touch them.

Every number plotted below is computed here from the same closed form the
citing module states in prose -- occupancy from K_D, exponential expansion and
contraction at the module's own rates, positive predictive value from
sensitivity, specificity and prevalence, the herd-immunity threshold
1 - 1/R0, and a Hill activation curve. Nothing is traced from a published
figure, so a figure and the module text around it cannot drift apart. Where a
curve is a stated model rather than a measurement, the caption says so in
those words.

Plots get a mechanical text check on top of the block-diagram checks in
diagramkit: any two labels whose boxes overlap, or a label that leaves the
canvas, is printed as `  ! name: ...`. Treat that output as a build failure.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "immunology"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFT = "#94a3b8"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"
PINK = "#db2777"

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

PROBLEMS: list[str] = []


def _text_check(fig, name: str) -> None:
    """Report labels that overlap each other or leave the canvas."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    ticks, drawn_ticks = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    ticks.add(id(lab))
                    on = lab.get_visible()
                    if on and lo - 1e-9 <= tk.get_loc() <= hi + 1e-9:
                        drawn_ticks.add(id(lab))
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.figure is fig
             and (id(t) not in ticks or id(t) in drawn_ticks)]
    boxes = []
    for t in texts:
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width == 0 or bb.height == 0:
            continue
        boxes.append((t.get_text().replace("\n", " / "), bb))
    for s, bb in boxes:
        # A 1.5% margin: raster previews hint glyphs a little wider than the
        # SVG metrics, so a caption that "just fits" here clips in a PNG.
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > 0.985 * W or bb.y1 > H + 1:
            msg = f"  ! {name}: {s!r} leaves the canvas"
            print(msg)
            PROBLEMS.append(msg)
    for i, (sa, a) in enumerate(boxes):
        for sb, b in boxes[i + 1:]:
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.0:
                msg = f"  ! {name}: {sa!r} overlaps {sb!r}"
                print(msg)
                PROBLEMS.append(msg)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band_in = 0.16 + 0.165 * lines
    band = band_in / fig.get_figheight()
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom",
             linespacing=1.5)
    _text_check(fig, name)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


import diagramkit  # noqa: E402
from diagramkit import Diagram  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


# ==========================================================================
# Shared models -- the same closed forms the modules state in prose.
# ==========================================================================


def occupancy(L: np.ndarray | float, kd: float) -> np.ndarray | float:
    """Fractional occupancy of a single site (module 03)."""
    return L / (L + kd)


def ppv(sens: float, spec: float, prev: float) -> float:
    """Positive predictive value from test performance and base rate."""
    return sens * prev / (sens * prev + (1 - spec) * (1 - prev))


def hill(a: np.ndarray, ka: float, n: float) -> np.ndarray:
    """Fractional response at antigen density `a` (module 12 theory)."""
    return a ** n / (ka ** n + a ** n)


# ==========================================================================
# Module 01 -- the search circuit
# ==========================================================================


def fig_search_circuit() -> None:
    d = Diagram(74.0, width_in=7.6, caption_lines=3)
    d.title("One infection, one circuit: antigen out, effectors back")

    tissue = d.box(17, 54, "Barrier tissue", w=28, h=14, kind="warn",
                   sub="resident sentinels\ndetect and contain")
    node = d.box(50, 54, "Draining lymph node", w=30, h=14, kind="key",
                 sub="rare antigen meets\nrare receptor")
    blood = d.box(83, 54, "Blood", w=24, h=14,
                  sub="thoracic duct\nto circulation")

    d.arrow(tissue, node, label="afferent\nlymph", shift=(0, 10.5))
    d.arrow(node, blood, label="efferent\nlymph", shift=(0, 10.5))

    naive = d.box(50, 26, "Naive lymphocytes", w=36, h=13, kind="inert",
                  sub="enter from blood, scan,\nmostly leave unchanged")
    d.arrow(naive, node)
    d.elbow(blood, naive, x=99.0)

    d.elbow(blood, tissue, y=6.0)
    d.note(50, 9.5, "effectors and antibody return to the inflamed site",
           ha="center", va="bottom")

    d.finish(
        "foundations-01-search-circuit.svg",
        "Antigen and dendritic cells leave tissue through afferent lymphatics; naive lymphocytes\n"
        "enter the node from blood; selected clones leave through efferent lymph and return to the\n"
        "inflamed site. Naive cells search lymphoid organs, effectors are licensed to enter tissue.")


# ==========================================================================
# Module 03 -- antibody architecture, and what affinity does not say
# ==========================================================================


def fig_antibody_architecture() -> None:
    """The Y, drawn to scale, with each region labelled by the job it does."""
    fig = plt.figure(figsize=(8.2, 4.8))
    ax = fig.add_axes((0.01, 0.16, 0.98, 0.82))
    ax._diagram = True
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BG)

    def limb(p, q, color, lw, z=3):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, linewidth=lw,
                solid_capstyle="round", zorder=z)

    # The molecule lives in the central third; every label sits outside it.
    HX, HY = 50.0, 15.0           # the hinge
    TOP = 40.0                    # the tips of both arms
    SPREAD = 9.0                  # horizontal half-reach of one heavy arm
    OFF = 3.1                     # how far outboard the light chain lies
    for s in (-1, 1):
        heavy_tip = (HX + s * SPREAD, TOP)
        limb((HX, HY), heavy_tip, BLUE, 10)
        # The light chain runs alongside the outer face and stops short of the
        # hinge: it pairs with V_H and C_H1 only, which is the Fab arm.
        base = (HX + s * (OFF + SPREAD * 0.28), HY + (TOP - HY) * 0.28)
        light_tip = (HX + s * (OFF + SPREAD), TOP)
        limb(base, light_tip, TEAL, 8)
        # The binding site is the cleft where the V_H and V_L tips meet.
        ax.plot([(heavy_tip[0] + light_tip[0]) / 2], [TOP + 1.2], marker="o",
                markersize=13, color=PINK, zorder=5,
                markeredgecolor="#ffffff", markeredgewidth=1.4)
    limb((HX, HY), (HX, 4.0), BLUE, 11)

    # Interchain disulfides at the hinge: two short rungs, drawn as such.
    for dy in (-1.1, 1.1):
        ax.plot([46.8, 53.2], [HY + dy, HY + dy], color=AMBER, linewidth=2.0,
                zorder=6)

    def leader(text, xy, xytext, color, ha):
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=9.5, color=color,
                    ha=ha, va="center", linespacing=1.35, zorder=8,
                    arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.9,
                                    shrinkA=4, shrinkB=2))

    ax.text(50, 46.5, "two identical binding sites", ha="center", va="center",
            color=INK, fontsize=10.5, weight="bold", zorder=8)
    leader("V$_H$ + V$_L$: the CDR loops that\ntouch the epitope, and the only\npart hypermutation edits",
           (36.0, 41.8), (2, 39), PINK, "left")
    leader("C$_H$1 + C$_L$ hold\nthe arm together", (43.3, 26.0), (2, 23), TEAL, "left")
    leader("hinge: two disulfides, and the\nreach between the arms, so avidity",
           (53.2, 15.0), (98, 17), AMBER, "right")
    leader("C$_H$2 + C$_H$3, the Fc stem: isotype\nlives here, and with it complement,\nFc receptors and transport",
           (50, 8.0), (98, 7), BLUE, "right")

    # Fab / Fc extents, as plain brackets well clear of the drawing.
    ax.annotate("", xy=(32, 42), xytext=(32, 17),
                arrowprops=dict(arrowstyle="<->", color=SOFT, lw=1.0))
    ax.text(33.5, 35, "Fab", color=SOFT, fontsize=10, weight="bold",
            ha="left", va="center", zorder=8)
    ax.annotate("", xy=(56, 14), xytext=(56, 4),
                arrowprops=dict(arrowstyle="<->", color=SOFT, lw=1.0))
    ax.text(57.5, 12.5, "Fc", color=SOFT, fontsize=10, weight="bold",
            ha="left", va="center", zorder=8)

    _finish(
        fig, "foundations-03-antibody-architecture.svg",
        "One molecule, two jobs. V(D)J recombination and somatic hypermutation shape the variable tips (pink) and so decide what is\n"
        "recognized; class switching replaces the constant stem and so decides what happens next, leaving the binding site untouched.\n"
        "Schematic: domains are drawn for legibility, not to crystallographic scale.")


def fig_affinity_kinetics() -> None:
    """Equal K_D, different kinetics: the module 03 antibody table, plotted."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9))

    # Panel 1: occupancy from K_D. The three antibodies of the module's table.
    L = np.logspace(-2, 3, 400)  # nM
    for kd, color, label in ((10.0, BLUE, "A and B: $K_D$ = 10 nM"),
                             (1.0, VIOLET, "C: $K_D$ = 1 nM")):
        ax1.semilogx(L, occupancy(L, kd), color=color, linewidth=2.2,
                     label=label)
        ax1.plot([kd], [0.5], marker="o", color=color, markersize=6, zorder=5)
    ax1.axhline(0.5, color=SOFT, linewidth=1.0, linestyle=(0, (4, 3)))
    ax1.set_xlabel("free antigen [L] (nM)")
    ax1.set_ylabel(r"occupancy $\theta = [L]/([L]+K_D)$")
    ax1.set_ylim(0, 1.03)
    ax1.set_title("$K_D$ is the half-occupancy concentration", fontsize=11)
    ax1.legend(loc="upper left", frameon=False, fontsize=9)
    # The 81-fold span from 10% to 90% occupancy, measured off the curve.
    ax1.annotate("81-fold in [L] from\n10% to 90% occupancy", xy=(10, 0.5),
                 xytext=(60, 0.20), fontsize=9, color=MUTED, ha="center",
                 arrowprops=dict(arrowstyle="->", color=SOFT, lw=1.0))

    # Panel 2: the same equilibrium, different dissociation. Complexes are
    # pre-formed, then antigen is washed away: bound fraction decays as
    # exp(-k_off t), with the module's measured off-rates.
    t = np.linspace(0, 3600, 600)  # seconds
    for koff, color, label in ((1e-3, BLUE, "A: $k_{off}$ = $10^{-3}$ s$^{-1}$"),
                               (1e-2, ORANGE, "B: $k_{off}$ = $10^{-2}$ s$^{-1}$")):
        ax2.plot(t / 60, np.exp(-koff * t), color=color, linewidth=2.2,
                 label=label)
        half = np.log(2) / koff / 60
        ax2.plot([half], [0.5], marker="o", color=color, markersize=6, zorder=5)
    ax2.axhline(0.5, color=SOFT, linewidth=1.0, linestyle=(0, (4, 3)))
    ax2.set_xlabel("time after antigen is removed (minutes)")
    ax2.set_ylabel("fraction still bound")
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, 1.03)
    ax2.set_title("equal $K_D$, 10-fold different lifetime", fontsize=11)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)

    ta = np.log(2) / 1e-3 / 60
    tb = np.log(2) / 1e-2 / 60
    _finish(
        fig, "im03-affinity-kinetics.svg",
        f"Left: the one-site binding curve of module 3. Both A and B sit at 50% occupancy at 10 nM, and the curve is shallow -- it takes\n"
        f"an 81-fold change in antigen to move from 10% to 90%. Right: the same equilibrium hides a 10-fold difference in complex\n"
        f"lifetime, {ta:.0f} min against {tb:.1f} min to lose half the bound antibody. In a flowing airway, that difference is the whole story.")


# ==========================================================================
# Module 04 -- the two presentation routes, and the third that bridges them
# ==========================================================================


def fig_presentation_routes() -> None:
    d = Diagram(78.0, caption_lines=3)
    d.title("Where the peptide came from decides who reads it")

    cols = [
        (17, "warn", "Cytosolic protein",
         "virus, tumour mutation,\nnormal turnover", "Cytosolic cleavage",
         "peptides pumped\ninto the ER", "Loaded onto MHC I",
         "most nucleated cells", "CD8 T cell", "kill the altered cell"),
        (50, "alt", "Engulfed protein",
         "captured from\noutside the cell", "Endosomal cleavage",
         "acidified\ncompartment", "Loaded onto MHC II",
         "professional APCs only", "CD4 T cell", "help and organize"),
        (83, "key", "Engulfed protein",
         "material from an\ninfected or dying cell", "Rerouted to MHC I",
         "cross-presentation", "Loaded onto MHC I",
         "dendritic cells only", "Naive CD8 T cell", "prime a new clone"),
    ]
    for x, kind, src, srcsub, mid, midsub, load, loadsub, cell, job in cols:
        a = d.box(x, 62, src, w=30, h=13, kind=kind, sub=srcsub)
        b = d.box(x, 44, mid, w=30, h=13, kind="op", sub=midsub)
        c = d.box(x, 26, load, w=30, h=13, kind="op", sub=loadsub)
        e = d.box(x, 9, cell, w=30, h=12, kind=kind, sub=job)
        d.arrow(a, b)
        d.arrow(b, c)
        d.arrow(c, e)

    d.finish(
        "foundations-04-presentation-routes.svg",
        "MHC class I reports what a cell is making; class II reports what it has swallowed.\n"
        "Cross-presentation is the exception that makes antiviral immunity possible: an uninfected\n"
        "dendritic cell routes captured material into the class I path and primes a naive CD8 clone.")


# ==========================================================================
# Module 05 -- a response is several curves with different clocks
# ==========================================================================


def fig_response_timeline() -> None:
    """Expansion, contraction and recall, at the rates module 5 computes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0),
                                   gridspec_kw={"width_ratios": (1.25, 1.0)})

    # Panel 1: the clone, at the module's own net rates. Growth g = +1.15/day
    # for 6 days from 20 cells, then g = -0.29/day; memory settles on the
    # plateau the module reads off its booster table.
    g_up, g_dn = np.log(1000) / 6, np.log(600 / 20000) / 12
    peak_t, n0 = 6.0, 20.0
    t1 = np.linspace(0, peak_t, 200)
    t2 = np.linspace(peak_t, 60, 400)
    n1 = n0 * np.exp(g_up * t1)
    floor = 600.0 * np.exp(g_dn * 6)  # the persistent pool the decay flattens onto
    n2 = floor + (n0 * np.exp(g_up * peak_t) - floor) * np.exp(g_dn * (t2 - peak_t))

    # Recall: the same expansion rate, from the memory pool rather than from 20.
    t3 = np.linspace(60, 66, 200)
    n3 = n2[-1] * np.exp(g_up * (t3 - 60))

    ax1.semilogy(np.concatenate([t1, t2, t3]), np.concatenate([n1, n2, n3]),
                 color=VIOLET, linewidth=2.3)
    ax1.axvline(60, color=SOFT, linewidth=1.0, linestyle=(0, (4, 3)))
    ax1.axhline(n0, color=GRID, linewidth=1.0)
    ax1.set_xlabel("days after exposure")
    ax1.set_ylabel("antigen-specific cells (log scale)")
    ax1.set_ylim(10, 4e5)
    ax1.set_xlim(0, 66)
    ax1.set_title("one clone: expand, contract, persist", fontsize=11)
    ax1.annotate(f"$g$ = +{g_up:.2f} day$^{{-1}}$\n(doubling in {np.log(2) / g_up * 24:.0f} h)",
                 xy=(3.0, 1500), xytext=(7.0, 60), fontsize=9, color=MUTED,
                 arrowprops=dict(arrowstyle="->", color=SOFT, lw=1.0))
    ax1.annotate(f"$g$ = {g_dn:.2f} day$^{{-1}}$", xy=(14, 4000),
                 xytext=(22, 40000), fontsize=9, color=MUTED,
                 arrowprops=dict(arrowstyle="->", color=SOFT, lw=1.0))
    ax1.text(61, 20, "booster", fontsize=9, color=MUTED, rotation=90,
             va="bottom")
    ax1.text(40, 1100, "memory pool: above baseline,\nfar below the peak",
             fontsize=9, color=MUTED, ha="center")

    # Panel 2: the booster table of module 5, as measured, with the fitted
    # single-exponential decay between day 28 and six months.
    days = np.array([0, 7, 28, 180])
    titre = np.array([20, 160, 640, 120])
    k = np.log(640 / 120) / (180 - 28)
    tt = np.linspace(28, 180, 200)
    ax2.semilogy(days, titre, marker="o", color=ORANGE, linewidth=2.0,
                 markersize=6, label="serum neutralization titre")
    ax2.semilogy(tt, 640 * np.exp(-k * (tt - 28)), color=SOFT, linewidth=1.4,
                 linestyle=(0, (5, 3)),
                 label=f"single exponential, $t_{{1/2}}$ = {np.log(2) / k:.0f} d")
    mem = np.array([3, 14, 85, 72])
    ax2.semilogy(days, mem, marker="s", color=GREEN, linewidth=2.0,
                 markersize=5, label="memory B cells per million")
    ax2.set_xlabel("days after the first dose")
    ax2.set_ylabel("measured value")
    ax2.set_xlim(-5, 190)
    ax2.set_ylim(2, 2000)
    ax2.set_title("the titre wanes; the reserve does not", fontsize=11)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)

    _finish(
        fig, "foundations-05-response-timeline.svg",
        f"Left: the module's two-phase model, drawn at the rates it computes -- +{g_up:.2f} day$^{{-1}}$ for six days from 20 cells, then {g_dn:.2f} day$^{{-1}}$ onto a\n"
        f"persistent pool, with a booster at day 60 starting from memory rather than from 20 cells. Right: the module's booster table. The\n"
        f"fitted half-life of {np.log(2) / k:.0f} days applies to that interval only, and the memory-B-cell row barely moves while the titre falls fivefold.")


# ==========================================================================
# Modules 07, 08 and 13 -- one base-rate figure for the whole thread
# ==========================================================================


def fig_base_rate() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))

    prev = np.logspace(-3, 0, 400)
    tests = [
        (0.90, 0.90, VIOLET, "autoantibody: 90% / 90%", 0.01),
        (0.90, 0.80, ORANGE, "food IgE: 90% / 80%", 0.05),
        (0.80, 0.90, TEAL, "peptide-TCR model: 80% / 90%", 0.10),
    ]
    for sens, spec, color, label, mark in tests:
        ax1.semilogx(prev, [ppv(sens, spec, p) for p in prev], color=color,
                     linewidth=2.2, label=label)
        v = ppv(sens, spec, mark)
        ax1.plot([mark], [v], marker="o", color=color, markersize=6, zorder=5)
        ax1.annotate(f"{v * 100:.0f}%", xy=(mark, v), xytext=(7, -11),
                     textcoords="offset points", fontsize=9, color=color)
    ax1.set_xlabel("prevalence in the tested population")
    ax1.set_ylabel("positive predictive value")
    ax1.set_ylim(0, 1.03)
    ax1.set_title("the same test, three populations", fontsize=11)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel 2: the allergy worked example as the 1,000 children it describes.
    sens, spec, p, n = 0.90, 0.80, 0.05, 1000
    tp = sens * p * n
    fn = (1 - sens) * p * n
    tn = spec * (1 - p) * n
    fp = (1 - spec) * (1 - p) * n
    bars = [("test\npositive", tp, fp), ("test\nnegative", fn, tn)]
    for i, (name, allergic, not_allergic) in enumerate(bars):
        ax2.bar(i, allergic, color=RED, width=0.56, label="allergic" if i == 0 else None)
        ax2.bar(i, not_allergic, bottom=allergic, color=SOFT, width=0.56,
                label="not allergic" if i == 0 else None)
        ax2.text(i, allergic / 2, f"{allergic:.0f}", ha="center", va="center",
                 color="#ffffff", fontsize=10, weight="bold")
        ax2.text(i, allergic + not_allergic / 2, f"{not_allergic:.0f}",
                 ha="center", va="center", color=INK, fontsize=10)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([b[0] for b in bars])
    ax2.set_ylabel("children out of 1,000")
    ax2.set_ylim(0, 900)
    ax2.set_title(f"PPV {tp / (tp + fp) * 100:.0f}%, NPV {tn / (tn + fn) * 100:.1f}%",
                  fontsize=11)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=False, fontsize=9)

    _finish(
        fig, "im07-base-rate-ppv.svg",
        f"Sensitivity and specificity describe the assay; the base rate decides what a positive result is worth. Left: the three worked\n"
        f"examples of modules 7, 8 and 13 on one axis -- performance is fixed along each curve, and only the population moves. Right: the\n"
        f"allergy example as counts. {fp:.0f} of the {tp + fp:.0f} positives are false, while a negative result is right {tn / (tn + fn) * 100:.1f}% of the time.")


# ==========================================================================
# Module 10 -- the threshold, and what an imperfect vaccine must deliver
# ==========================================================================


def fig_herd_coverage() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))

    r0 = np.linspace(1.05, 18, 500)
    pc = 1 - 1 / r0
    ax1.plot(r0, 100 * pc, color=BLUE, linewidth=2.3)
    for mark, color, name, off, ha in ((4.0, VIOLET, "$R_0$ = 4", (8, -24), "left"),
                                       (15.0, RED, "measles-like\n$R_0$ = 15", (-10, -44), "right")):
        v = 100 * (1 - 1 / mark)
        ax1.plot([mark], [v], marker="o", color=color, markersize=6, zorder=5)
        ax1.annotate(f"{name}\n{v:.0f}%", xy=(mark, v), xytext=off, ha=ha,
                     textcoords="offset points", fontsize=9, color=color)
    ax1.set_xlabel("$R_0$")
    ax1.set_ylabel("immune fraction at the threshold (%)")
    ax1.set_ylim(0, 102)
    ax1.set_xlim(1, 18)
    ax1.set_title("$p_c = 1 - 1/R_0$", fontsize=11)

    # Panel 2: required coverage p_c / VE_T, and where it leaves the page.
    for ve, color in ((1.00, SOFT), (0.95, BLUE), (0.80, ORANGE), (0.60, RED)):
        need = 100 * (1 - 1 / r0) / ve
        feasible = need <= 100
        ax2.plot(r0[feasible], need[feasible], color=color, linewidth=2.1,
                 label=f"$VE_T$ = {ve:.0%}")
        if not feasible.all():
            cut = r0[feasible][-1]
            ax2.plot([cut], [100], marker="o", color=color, markersize=5,
                     zorder=5)
    ax2.axhline(100, color=INK, linewidth=1.1)
    ax2.set_xlabel("$R_0$")
    ax2.set_ylabel("coverage required, $p_c / VE_T$ (%)")
    ax2.set_ylim(0, 118)
    ax2.set_xlim(1, 18)
    ax2.set_title("above the line, coverage alone cannot get there", fontsize=11)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)

    cut80 = 1 / (1 - 0.80)
    _finish(
        fig, "im10-herd-coverage.svg",
        f"Left: the homogeneous-mixing threshold. Right: the same threshold divided by what the vaccine actually delivers against\n"
        f"acquisition or onward transmission. A vaccine that is {0.80:.0%} effective reaches the threshold only while $R_0$ stays below {cut80:.0f}; beyond\n"
        f"that the requirement exceeds 100% coverage. Both panels assume durable, homogeneous protection, which real populations violate.")


# ==========================================================================
# Module 12 -- the target-density window
# ==========================================================================


def fig_target_density_window() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.1))

    # Two log-normal antigen-density populations, drawn as the densities they
    # are, with Hill activation curves of two different steepnesses on top.
    x = np.logspace(1.0, 5.0, 600)
    def lognorm(x, mu, sigma):
        return np.exp(-((np.log10(x) - mu) ** 2) / (2 * sigma ** 2))

    healthy = lognorm(x, 2.3, 0.33)
    disease = lognorm(x, 3.8, 0.38)
    ax.fill_between(x, 0, healthy, color=BLUE, alpha=0.18)
    ax.plot(x, healthy, color=BLUE, linewidth=1.8)
    ax.fill_between(x, 0, disease, color=RED, alpha=0.18)
    ax.plot(x, disease, color=RED, linewidth=1.8)
    ax.text(10 ** 2.3, 1.04, "healthy cells", color=BLUE, ha="center", fontsize=10)
    ax.text(10 ** 3.8, 1.04, "disease cells", color=RED, ha="center", fontsize=10)

    for ka, n, color, label in ((10 ** 2.6, 1.0, AMBER, "$n$ = 1: shallow"),
                                (10 ** 3.1, 4.0, VIOLET, "$n$ = 4: steep")):
        ax.plot(x, hill(x, ka, n), color=color, linewidth=2.2,
                linestyle=(0, (5, 2.5)) if n == 1 else "-", label=label)

    ax.set_xscale("log")
    ax.set_xlabel("antigen molecules per cell")
    ax.set_ylabel("cell frequency / response fraction")
    ax.set_ylim(0, 1.16)
    ax.set_xlim(10 ** 1.2, 10 ** 4.8)
    ax.legend(loc="center left", frameon=False, fontsize=9,
              title="CAR activation", title_fontsize=9)

    span1 = 81 ** (1 / 1.0)
    span4 = 81 ** (1 / 4.0)
    _finish(
        fig, "im12-target-density-window.svg",
        f"A CAR does not see a target as present or absent: it sees a density, and both cell populations are distributions. The shallow\n"
        f"curve ($n$ = 1) needs a {span1:.0f}-fold density gap to go from 10% to 90% of maximal response and so cannot separate these\n"
        f"populations cleanly; the steep curve ($n$ = 4) needs only {span4:.0f}-fold. Illustrative distributions; the Hill form is the module's stated model.")


# ==========================================================================
# Module 13 -- what each gate in a validation pipeline buys
# ==========================================================================


def fig_validation_pipeline() -> None:
    d = Diagram(54.0, caption_lines=3)
    d.title("A model earns a stronger claim at each gate")

    gates = d.row(
        40, 1,
        [("Discovery", "multi-omic\nfeatures", "inert"),
         ("Split", "patient, then\nsite", "op"),
         ("Validate", "calibration\n+ PR curve", "op"),
         ("Use", "changes a\ndecision", "alt"),
         ("Test", "perturb\n+ rescue", "key")],
        w=17.5, h=15, gap=3.0)

    claims = d.row(
        12, 4,
        [("Association", '"the feature differs"', "inert"),
         ("Prediction", '"it transports"', "op"),
         ("Mechanism", '"changing it changes\nthe outcome"', "key")],
        w=28, h=14, gap=5.0)

    for g, c in ((gates[1], claims[0]), (gates[2], claims[1]), (gates[4], claims[2])):
        d.arrow(g, c, dashed=True, color=SOFT)

    d.finish(
        "im13-validation-pipeline.svg",
        "Profiling more cells improves each patient's estimate; it does not add patients. Each gate\n"
        "licenses one more word: a locked patient-level split buys 'associated', an external site buys\n"
        "'predicts', and only perturbation with rescue buys 'causes'.")


FIGURES = [
    fig_search_circuit,
    fig_antibody_architecture,
    fig_affinity_kinetics,
    fig_presentation_routes,
    fig_response_timeline,
    fig_base_rate,
    fig_herd_coverage,
    fig_target_density_window,
    fig_validation_pipeline,
]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for f in FIGURES:
        if not only or f.__name__ in only:
            f()
    print(f"{len(PROBLEMS)} text problems in plots")
