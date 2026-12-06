#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Semiconductor Pipeline course.

Run with:

    uv run tools/course-figures/semiconductor_figures.py

Figures are written as SVG into `static/courses/semiconductor-pipeline/`.
Set FIG_PREVIEW_DIR to also write PNG previews.

Every number plotted below is either computed from a closed form the module
text states (dies per wafer, Poisson and Murphy yield, compound package yield,
the roofline, HBM per-stack bandwidth = bus width x pin rate), or a sourced
market figure that the module cites next to the figure (Counterpoint's HBM
revenue-share series). The photos and older PNG diagrams in the same folder
are not generated here; see courses/semiconductor-pipeline/FIGURES.md.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "semiconductor-pipeline"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"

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
    fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# Closed forms from module 03 (theory tab)
# --------------------------------------------------------------------------

WAFER_MM = 300.0
RETICLE_MM2 = 26.0 * 33.0  # 858 mm^2, the standard scanner exposure field


def dies_per_wafer(area_mm2, d_mm=WAFER_MM):
    """DPW ~ pi d^2 / (4A) - pi d / sqrt(2A), floored (module 03)."""
    a = np.asarray(area_mm2, dtype=float)
    return np.floor(np.pi * d_mm**2 / (4 * a) - np.pi * d_mm / np.sqrt(2 * a))


def poisson_yield(area_mm2, d_per_cm2):
    return np.exp(-np.asarray(area_mm2) / 100.0 * d_per_cm2)


def murphy_yield(area_mm2, d_per_cm2):
    lam = np.asarray(area_mm2) / 100.0 * d_per_cm2
    return ((1.0 - np.exp(-lam)) / lam) ** 2


# --------------------------------------------------------------------------
# 1. Yield versus die area (module 03)
# --------------------------------------------------------------------------


def fig_yield_vs_area() -> None:
    area = np.linspace(10, 900, 400)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for d, color in ((0.05, GREEN), (0.1, BLUE), (0.2, RED)):
        ax.plot(area, poisson_yield(area, d), color=color, lw=2.0,
                label=f"Poisson, $D$ = {d} /cm$^2$")
        ax.plot(area, murphy_yield(area, d), color=color, lw=1.6, ls="--",
                label=f"Murphy, $D$ = {d} /cm$^2$")
    ax.axvline(RETICLE_MM2, color=MUTED, ls=":", lw=1.2)
    ax.text(RETICLE_MM2 - 8, 0.97, "reticle field\n26 x 33 mm = 858 mm$^2$",
            ha="right", va="top", fontsize=9, color=MUTED)
    # The module 03 lab's two logic scenarios.
    for a, d, label, xt, yt in ((120, 0.08, "edge_ai_soc\n120 mm$^2$, $D$=0.08", 60, 0.30),
                                (820, 0.05, "datacenter_gpu\n820 mm$^2$, $D$=0.05", 560, 0.03)):
        y = float(poisson_yield(a, d))
        ax.plot([a], [y], "o", color=INK, ms=6, zorder=5)
        ax.annotate(f"{label}\nY = {y:.3f}", xy=(a, y), xytext=(xt, yt),
                    fontsize=9, color=INK, ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(0, 900)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("die area $A$ (mm$^2$)")
    ax.set_ylabel("fraction of dies with no fatal defect")
    ax.set_title("Big dies are punished exponentially, and clustering softens the blow")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.17))
    _finish(
        fig,
        "03-yield-vs-die-area.svg",
        "Closed forms from the module: Poisson $Y = e^{-AD}$ (solid) and Murphy $Y = ((1 - e^{-AD})/(AD))^2$ (dashed), with $A$ in cm$^2$.\n"
        "At the same defect density the Murphy model is more forgiving for big dies, because clustered defects tend to\n"
        "land on dies that are already bad. Dots are the lab's two logic scenarios under its Poisson model.",
    )


# --------------------------------------------------------------------------
# 2. Dies, good dies and cost per good die versus die area (module 03)
# --------------------------------------------------------------------------


def fig_cost_per_good_die() -> None:
    area = np.linspace(20, 858, 400)
    gross = dies_per_wafer(area)
    wafer_cost = 20_000.0
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    ax = axes[0]
    ax.plot(area, gross, color=INK, lw=2.0, label="candidate dies (DPW)")
    for d, color in ((0.1, BLUE), (0.2, RED)):
        ax.plot(area, gross * poisson_yield(area, d), color=color, lw=1.8,
                label=f"good dies, $D$ = {d} /cm$^2$")
    ax.set_yscale("log")
    ax.set_xlim(0, 880)
    ax.set_xlabel("die area $A$ (mm$^2$)")
    ax.set_ylabel("dies per 300 mm wafer (log scale)")
    ax.set_title("Fewer sites, and fewer of them good")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for d, color in ((0.1, BLUE), (0.2, RED)):
        good = gross * poisson_yield(area, d)
        per_mm2 = wafer_cost / good / area
        ax.plot(area, per_mm2, color=color, lw=1.8, label=f"$D$ = {d} /cm$^2$")
        end = per_mm2[-1]
        ax.annotate(f"\\${end:.2f}/mm$^2$", xy=(area[-1], end), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9,
                    color=color)
    ideal = wafer_cost / (np.pi * WAFER_MM**2 / 4)
    ax.axhline(ideal, color=MUTED, ls=":", lw=1.2)
    ax.text(860, ideal * 0.9, f"wafer cost / wafer area: \\${ideal:.3f}/mm$^2$",
            fontsize=9, color=MUTED, va="top", ha="right")
    ax.set_xlim(0, 880)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("die area $A$ (mm$^2$)")
    ax.set_ylabel("cost per good mm$^2$ of silicon (USD)")
    ax.set_title("Each good mm$^2$ gets dearer as the die grows")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    _finish(
        fig,
        "03-cost-per-good-die.svg",
        "Closed forms from the module: DPW $= \\pi d^2/(4A) - \\pi d/\\sqrt{2A}$ on a $d$ = 300 mm wafer, times Poisson yield.\n"
        "Right: an illustrative USD 20,000 processed wafer divided by the good silicon it produces. If cost scaled with area,\n"
        "the curves would be flat; edge loss and yield make a reticle-sized die cost several times more per mm$^2$ than a small one.",
    )


# --------------------------------------------------------------------------
# 3. Compound package yield versus HBM stack count (module 06)
# --------------------------------------------------------------------------


def fig_package_yield() -> None:
    n = np.arange(0, 13)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    y_logic, y_asm = 0.98, 0.98
    for y_hbm, color in ((0.995, GREEN), (0.98, BLUE), (0.95, RED)):
        y = y_logic * y_hbm**n * y_asm
        ax.plot(n, y, "o-", color=color, lw=1.8, ms=4.5,
                label=f"each HBM stack {y_hbm:.1%} good")
        ax.annotate(f"{y[8]:.1%}", xy=(8, y[8]), xytext=(-6, -6),
                    textcoords="offset points", fontsize=9, color=color, va="top",
                    ha="right")
    ax.axvline(8, color=MUTED, ls=":", lw=1.1)
    ax.text(8.15, 0.985, "8 stacks", fontsize=9, color=MUTED, va="top")
    ax.set_xlim(-0.3, 12.3)
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(n)
    ax.set_xlabel("HBM stacks attached to one package")
    ax.set_ylabel("package yield $Y_{package}$")
    ax.set_title("Every attach point multiplies in another chance to lose the module")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _finish(
        fig,
        "06-package-yield.svg",
        "Closed form from the module: $Y_{package} \\approx Y_{logic} \\times Y_{HBM}^{\\,n} \\times Y_{assembly}$, with illustrative $Y_{logic} = Y_{assembly}$ = 98%.\n"
        "A 3-point drop in per-stack yield (98% to 95%) costs about 18 points of package yield at 8 stacks, which is why\n"
        "known-good-die testing before attach is worth so much: a failed package scraps the good parts along with the bad one.",
    )


# --------------------------------------------------------------------------
# 4. Roofline for the module 07 toy chip
# --------------------------------------------------------------------------


def fig_roofline() -> None:
    peak, bw = 800.0, 3.35  # TFLOP/s, TB/s, the module 07 lab constants
    ridge = peak / bw
    x = np.logspace(-1, 3.3, 400)
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.loglog(x, np.minimum(peak, bw * x), color=INK, lw=2.2)
    ax.loglog(x, bw * x, color=MUTED, lw=1.0, ls="--")
    ax.axvline(ridge, color=MUTED, ls=":", lw=1.1)
    ax.text(ridge * 1.08, 1.2, f"ridge point\n{peak:.0f} / {bw} = {ridge:.0f} FLOP/byte",
            fontsize=9, color=MUTED)
    ax.text(0.35, bw * 0.35 * 1.9, f"bandwidth roof: {bw} TB/s x I", rotation=33,
            fontsize=9, color=MUTED)
    ax.text(1.0, peak * 1.15, f"compute roof: {peak:.0f} TFLOP/s", ha="left", fontsize=9,
            color=MUTED)
    scenarios = (("layer_norm", 0.75, RED, (10, -4)), ("attention_scores", 16.0, AMBER, (10, -4)),
                 ("dense_matmul", 280.0, GREEN, (10, -12)))
    for name, inten, color, off in scenarios:
        p = min(peak, bw * inten)
        ax.plot([inten], [p], "o", color=color, ms=8, zorder=5)
        ax.annotate(f"{name}\nI = {inten:g}, {p:.1f} TFLOP/s", xy=(inten, p), xytext=off,
                    textcoords="offset points", fontsize=9, color=color,
                    ha="left" if off[0] > 0 else "right", va="top")
    ax.set_xlim(0.1, 2000)
    ax.set_ylim(0.2, 2500)
    ax.set_xlabel("arithmetic intensity $I$ (FLOP per byte moved)")
    ax.set_ylabel("attainable TFLOP/s")
    ax.set_title("Left of the ridge, only bandwidth helps; right of it, only compute does")
    _finish(
        fig,
        "07-roofline.svg",
        "Closed form from the module: $P = \\min(P_{peak}, B \\times I)$ for the lab's toy chip, $P_{peak}$ = 800 TFLOP/s and $B$ = 3.35 TB/s.\n"
        "The three dots are the lab's scenarios. Two sit on the sloped bandwidth roof, so more matrix units would not move them;\n"
        "only dense_matmul reuses each byte enough to reach the compute roof.",
    )


# --------------------------------------------------------------------------
# 5. HBM per-stack bandwidth by generation (module 06)
# --------------------------------------------------------------------------

# (label, bus width in bits, pin rate in Gb/s, basis) -- sources in module 06 theory.
HBM_GENERATIONS = (
    ("HBM\n(2013)", 1024, 1.0, "JEDEC"),
    ("HBM2\n(2016)", 1024, 2.0, "JEDEC"),
    ("HBM2E\n(2020)", 1024, 3.2, "JEDEC"),
    ("HBM3\n(2022)", 1024, 6.4, "JEDEC"),
    ("HBM3E\n(2024)", 1024, 9.2, "vendor"),
    ("HBM4\n(2025 spec)", 2048, 8.0, "JEDEC"),
    ("HBM4\n(2026 parts)", 2048, 11.0, "vendor"),
)


def fig_hbm_bandwidth() -> None:
    bw = np.array([w * r / 8.0 for _, w, r, _ in HBM_GENERATIONS])  # GB/s
    colors = [BLUE if w == 1024 else VIOLET for _, w, _, _ in HBM_GENERATIONS]
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    bars = ax.bar(range(len(bw)), bw / 1000.0, color=colors, width=0.62)
    for i, (bar, (_, w, r, basis)) in enumerate(zip(bars, HBM_GENERATIONS)):
        if basis == "vendor":
            bar.set_hatch("//")
            bar.set_edgecolor(BG)
        ax.text(i, bw[i] / 1000.0 + 0.05, f"{bw[i] / 1000.0:.2f} TB/s", ha="center",
                va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(bw)))
    ax.set_xticklabels([f"{lab}\n{w} x {r:g} Gb/s" for lab, w, r, _ in HBM_GENERATIONS],
                       fontsize=9)
    ax.set_ylabel("peak bandwidth per stack (TB/s)")
    ax.set_ylim(0, 3.2)
    ax.grid(axis="x", visible=False)
    ax.set_title("Pin rates climbed for a decade; HBM4 doubled the bus instead")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Rectangle((0, 0), 1, 1, color=VIOLET),
        plt.Rectangle((0, 0), 1, 1, facecolor=MUTED, hatch="//", edgecolor=BG),
    ]
    ax.legend(handles, ["1,024-bit bus", "2,048-bit bus", "vendor part, above JEDEC baseline"],
              frameon=False, fontsize=9, loc="upper left")
    _finish(
        fig,
        "06-hbm-bandwidth-by-generation.svg",
        "Closed form: per-stack bandwidth = bus width (bits) x pin rate (Gb/s) / 8, both printed under each bar. Solid bars use the JEDEC\n"
        "baseline pin rate; hatched bars use shipping vendor parts (HBM3E at 9.2 Gb/s; 2026 HBM4 at about 11 Gb/s, which suppliers\n"
        "describe only as \"above 11\"). An accelerator's total is this times its stack count. Sources are cited in the module text.",
    )


# --------------------------------------------------------------------------
# 6. HBM revenue share by supplier (module 17), Counterpoint Research
# --------------------------------------------------------------------------

HBM_SHARE = (
    # quarter, SK hynix, Samsung, Micron (% of HBM revenue; Counterpoint, Sep 2026)
    ("Q2 2025", 64, 15, 21),
    ("Q3 2025", 56, 23, 21),
    ("Q4 2025", 57, 22, 21),
    ("Q1 2026", 58, 21, 21),
    ("Q2 2026", 50, 33, 18),
)


def fig_hbm_share() -> None:
    q = [row[0] for row in HBM_SHARE]
    data = np.array([row[1:] for row in HBM_SHARE], dtype=float)
    names = ("SK hynix", "Samsung", "Micron")
    colors = (BLUE, TEAL, AMBER)
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    left = np.zeros(len(q))
    y = np.arange(len(q))[::-1]
    for j, (name, color) in enumerate(zip(names, colors)):
        ax.barh(y, data[:, j], left=left, color=color, height=0.62, label=name)
        for i in range(len(q)):
            ax.text(left[i] + data[i, j] / 2, y[i], f"{data[i, j]:.0f}%", ha="center",
                    va="center", fontsize=9.5, color="white")
        left += data[:, j]
    ax.set_yticks(y)
    ax.set_yticklabels(q)
    ax.set_xlim(0, 102)
    ax.set_xlabel("share of global HBM revenue (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("A generation boundary is where share moves")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _finish(
        fig,
        "17-hbm-revenue-share.svg",
        "Data: Counterpoint Research, Global DRAM and HBM market share (published September 2, 2026). Revenue share, rounded,\n"
        "so rows may not sum to 100. Samsung began shipping HBM4 in February 2026; its share jumped the next quarter. Bit share,\n"
        "stack count and qualified capacity can tell a different story; label which one you quote.",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_yield_vs_area()
    fig_cost_per_good_die()
    fig_package_yield()
    fig_roofline()
    fig_hbm_bandwidth()
    fig_hbm_share()


if __name__ == "__main__":
    main()
