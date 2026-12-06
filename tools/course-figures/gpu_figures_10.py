"""Figures for module 10, tiled matrix multiply."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from gpu_fundamentals_figures import (
    AMBER, BG, FIG_W, GRID, INK, MUTED, REF, REF_BAR, SOFTGREY, TEAL, TEAL_FILL, VIOLET,
    VIOLET_FILL, _finish, canvas, label_bars, load_data,
)


def _rect(ax, x0, y0, w, h, *, fill="white", edge=MUTED, lw=0.9, ls="-", z=2, hatch=None):
    ax.add_patch(mpatches.Rectangle((x0, y0), w, h, facecolor=fill, edgecolor=edge,
                                    linewidth=lw, linestyle=ls, zorder=z, hatch=hatch))


def _arrow(ax, a, b, *, color=INK, rad=0.0, lw=1.3, style="-|>"):
    ax.add_patch(mpatches.FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13,
                                          linewidth=lw, color=color, zorder=6,
                                          connectionstyle=f"arc3,rad={rad}",
                                          shrinkA=0, shrinkB=0))


def fig_tiling() -> None:
    """A row-panel of A times a column-panel of B, one tile at a time, into one C tile."""
    fig, ax = canvas((-0.35, 12.75), (-1.75, 11.75), width_in=6.4,
                     pad_in=(0.05, 0.05, 0.0, 0.05))

    T = 1.0                      # one tile edge
    M = N = 5                    # C is 5 x 5 tiles
    Kw = 4.5                     # K is 4.5 tiles: the last k-tile is partial
    nk = 5                       # ceil(K / TILE)
    ax_, bx_ = 0.5, 6.0          # left edges of A and of C/B
    by0 = M + 1.0                # bottom of B's tile grid
    br, bc = 2, 3                # this block's tile row (from top) and column
    t_now = 1                    # the k-step being drawn

    # Tile grid lines, faint.
    for i in range(nk + 1):
        ax.plot([ax_ + i * T] * 2, [0, M], color=GRID, lw=0.8, zorder=1)
        ax.plot([bx_, bx_ + N], [by0 + i * T] * 2, color=GRID, lw=0.8, zorder=1)
    for j in range(M + 1):
        ax.plot([ax_, ax_ + nk * T], [j, j], color=GRID, lw=0.8, zorder=1)
        ax.plot([bx_, bx_ + N], [j, j], color=GRID, lw=0.8, zorder=1)
    for j in range(N + 1):
        ax.plot([bx_ + j] * 2, [0, M], color=GRID, lw=0.8, zorder=1)
        ax.plot([bx_ + j] * 2, [by0, by0 + nk * T], color=GRID, lw=0.8, zorder=1)

    # Matrix outlines (A is K = 4.5 tiles wide; B is 4.5 tiles tall).
    _rect(ax, ax_, 0, Kw, M, fill="none", edge=INK, lw=1.3, z=4)
    _rect(ax, bx_, by0 + (nk - Kw), N, Kw, fill="none", edge=INK, lw=1.3, z=4)
    _rect(ax, bx_, 0, N, M, fill="none", edge=INK, lw=1.3, z=4)

    # Row-panel of A and column-panel of B that this block reads.
    ya = M - (br + 1) * T
    _rect(ax, ax_, ya, nk * T, T, fill=VIOLET_FILL, edge=VIOLET, lw=0.9, z=2)
    xb = bx_ + bc * T
    _rect(ax, xb, by0, T, nk * T, fill=VIOLET_FILL, edge=VIOLET, lw=0.9, z=2)
    # The out-of-range slice of the last k-tile: zero-filled, not loaded.
    _rect(ax, ax_ + Kw, ya, nk * T - Kw, T, fill="white", edge=AMBER, ls=(0, (3, 2)), z=3,
          hatch="////")
    _rect(ax, xb, by0, T, nk * T - Kw, fill="white", edge=AMBER, ls=(0, (3, 2)), z=3,
          hatch="////")
    # Current k-step tiles.
    _rect(ax, ax_ + t_now * T, ya, T, T, fill=VIOLET, edge=VIOLET, z=3)
    ybt = by0 + nk * T - (t_now + 1) * T
    _rect(ax, xb, ybt, T, T, fill=VIOLET, edge=VIOLET, z=3)
    # The block's C tile.
    _rect(ax, xb, ya, T, T, fill=TEAL_FILL, edge=TEAL, lw=1.8, z=5)
    ax.text(xb + 0.5, ya + 0.5, "C\ntile", ha="center", va="center", fontsize=9.5,
            color=TEAL, zorder=6, linespacing=1.05, fontweight="semibold")

    # Shared memory: As directly above A's current tile, Bs level with B's,
    # so both loads are straight arrows.
    ys = ybt + 0.5                       # centre line of the staging row
    sa = ax_ + t_now * T + 0.5           # As centred over the current A tile
    _rect(ax, sa - 0.75, ys - 0.75, 1.5, 1.5, fill=VIOLET_FILL, edge=VIOLET, lw=1.3, z=3)
    _rect(ax, 3.3, ys - 0.75, 1.5, 1.5, fill=VIOLET_FILL, edge=VIOLET, lw=1.3, z=3)
    ax.text(sa, ys, "As", ha="center", va="center", fontsize=12, color=INK, zorder=5)
    ax.text(4.05, ys, "Bs", ha="center", va="center", fontsize=12, color=INK, zorder=5)
    _rect(ax, 0.75, ys - 1.1, 4.4, 2.2, fill="none", edge=SOFTGREY, ls=(0, (4, 3)), z=1)
    ax.text(0.75, ys + 1.3, "one block's shared memory", ha="left", va="bottom",
            fontsize=10, color=MUTED)

    _arrow(ax, (sa, ya + T), (sa, ys - 0.75), color=VIOLET)
    _arrow(ax, (xb, ys), (4.8, ys), color=VIOLET)
    _arrow(ax, (4.05, ys - 1.1), (xb + 0.05, ya + T - 0.05), color=TEAL, lw=1.5)
    ax.text(5.35, 6.35, "TILE multiply-adds\nper thread, per step", ha="right", va="center",
            fontsize=10, color=TEAL, linespacing=1.2)

    # March direction.
    _arrow(ax, (ax_ + 0.1, ya - 0.33), (ax_ + nk * T - 0.1, ya - 0.33), color=MUTED, lw=1.0)
    ax.text(ax_ + Kw / 2, ya - 0.72, "step t = 0, 1, 2, ... along K", ha="center",
            va="center", fontsize=10, color=MUTED, zorder=7,
            bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
    _arrow(ax, (xb + T + 0.3, by0 + nk * T - 0.1), (xb + T + 0.3, by0 + 0.1),
           color=MUTED, lw=1.0)

    # Names.
    ax.text(ax_ + Kw / 2, -0.45, "A  (M × K)", ha="center", va="center", fontsize=11.5)
    ax.text(bx_ + N / 2, -0.45, "C  (M × N)", ha="center", va="center", fontsize=11.5)
    ax.text(bx_ + N + 0.25, by0 + nk * T - Kw / 2, "B\n(K × N)", ha="left",
            va="center", fontsize=11.5)
    ax.text(6.2, -1.2, "hatched: past the edge of A or B, zero-filled", ha="center",
            va="center", fontsize=10, color=AMBER)

    _finish(
        fig, "10-tiling.svg",
        "One block computes one tile of C (teal) from the row-panel of A and column-panel of B (light "
        "violet), one tile pair per step (dark): copy into shared memory, sync, TILE multiply-adds per "
        "thread, sync, step along K. K is not a multiple of TILE here, so the last tiles are partly "
        "zero-filled.",
    )


def fig_gflops() -> None:
    """Measured GFLOP/s of the lab's kernels against cuBLAS and the FP32 peak."""
    data = load_data("10_matmul.json")
    rows = {r["label"]: r["gflops"] for r in data["sizes"]["2048"]}
    bars = [
        ("naive, threadIdx.x down a column of C", rows["naive, x down a column"], AMBER),
        ("naive, threadIdx.x along a row of C", rows["naive, x along a row"], AMBER),
        ("tiled, TILE = 16 (the lab)", rows["tiled, TILE=16"], VIOLET),
        ("tiled, TILE = 32", rows["tiled, TILE=32"], VIOLET),
        ("cuBLAS SGEMM, n = 1024", data["reference_cublas_gflops"]["1024"], REF_BAR),
        ("cuBLAS SGEMM, n = 4096", data["reference_cublas_gflops"]["4096"], REF_BAR),
    ]
    peak = data["peak_gflops"]

    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    ys = list(range(len(bars)))[::-1]
    vals = [v / 1e3 for _, v, _ in bars]
    ax.barh(ys, vals, height=0.64, color=[c for _, _, c in bars], zorder=2)
    label_bars(ax, ys, vals, lambda v: f"{v:.2f}", pad=0.12, bold={2})
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars])
    ax.get_yticklabels()[2].set_fontweight("semibold")
    ax.get_yticklabels()[2].set_color(VIOLET)
    ax.tick_params(axis="y", length=0)
    ax.axvline(peak / 1e3, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(peak / 1e3 - 0.12, ys[-1], "FP32 peak\n9.1", ha="right", va="center",
            fontsize=10, color=REF)
    ax.set_xlim(0, 10)
    ax.set_xlabel("TFLOP/s (n = 2048 for the lab kernels)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    _finish(
        fig, "10-gflops.svg",
        "Measured on the reference RTX 2070 SUPER; this lab's kernels (amber: naive, violet: tiled) are "
        "the median of five trials. Grey: cuBLAS on the same card, measured with the cuBLAS library "
        "installed separately.",
    )


FIGURES = [fig_tiling, fig_gflops]
