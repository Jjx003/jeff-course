"""Module 6 figures: the tiled transpose, shared-memory banks, and the measurements."""

from __future__ import annotations

import colorsys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from gpu_fundamentals_figures import (
    AMBER,
    FIG_W,
    INK,
    MODEL,
    MUTED,
    REF_BAR,
    SOFTGREY,
    TEAL,
    TEAL_FILL,
    VIOLET,
    VIOLET_FILL,
    _finish,
    canvas,
    load_data,
)


def _grid(ax, x0, y0, n, cell, face="white", edge=SOFTGREY):
    for i in range(n):
        for j in range(n):
            ax.add_patch(mpatches.Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell,
                                            facecolor=face, edgecolor=edge, linewidth=0.5))


def fig_tiled_transpose() -> None:
    """Warp w reads row w of the input tile, the block syncs, warp w writes row w of the output tile."""
    n, cell, w = 8, 0.5, 2
    side = n * cell
    gap = 2.6
    xs = [0.0, side + gap, 2 * (side + gap)]
    top = 4.0
    fig, ax = canvas((-0.9, xs[2] + side + 0.9), (-1.75, top + 0.75),
                     pad_in=(0.1, 0.1, 0.0, 0.08))
    for x0 in xs:
        _grid(ax, x0, top, n, cell)
    # Input: row w (violet). Shared: row w (violet) and column w (teal). Output: row w (teal).
    for j in range(n):
        for x0 in (xs[0], xs[1]):
            ax.add_patch(mpatches.Rectangle((x0 + j * cell, top - (w + 1) * cell), cell, cell,
                                            facecolor=VIOLET_FILL, edgecolor=VIOLET,
                                            linewidth=1.1))
    for i in range(n):
        ax.add_patch(mpatches.Rectangle((xs[1] + w * cell, top - (i + 1) * cell), cell, cell,
                                        facecolor=TEAL_FILL if i != w else "#d9e8e6",
                                        edgecolor=TEAL, linewidth=1.1))
    for j in range(n):
        ax.add_patch(mpatches.Rectangle((xs[2] + j * cell, top - (w + 1) * cell), cell, cell,
                                        facecolor=TEAL_FILL, edgecolor=TEAL, linewidth=1.1))
    titles = [("in", "global memory"), ("tile", "shared memory"), ("out", "global memory")]
    for x0, (t, where) in zip(xs, titles):
        ax.text(x0 + side / 2, top + 0.42, t, ha="center", va="bottom", fontsize=11.5,
                color=INK, fontweight="semibold", family="monospace")
        ax.text(x0 + side / 2, top + 0.1, where, ha="center", va="bottom", fontsize=10,
                color=MUTED)
    ax.text(xs[0] - 0.12, top - (w + 0.5) * cell, "row w", ha="right", va="center",
            fontsize=10, color=VIOLET)
    ax.text(xs[2] + side + 0.12, top - (w + 0.5) * cell, "row w", ha="left", va="center",
            fontsize=10, color=TEAL)
    ax.text(xs[1] + (w + 0.5) * cell, top - side - 0.12, "column w", ha="center", va="top",
            fontsize=10, color=TEAL)

    y_arrow = top - (w + 0.5) * cell
    for a, b, col, phase, what in ((xs[0] + side, xs[1], VIOLET, "phase 1", "coalesced\nread"),
                                   (xs[1] + side, xs[2], TEAL, "phase 2", "coalesced\nwrite")):
        ax.annotate("", xy=(b - 0.12, y_arrow), xytext=(a + 0.12, y_arrow),
                    arrowprops=dict(arrowstyle="-|>", color=col, linewidth=1.4,
                                    mutation_scale=13))
        ax.text((a + b) / 2, y_arrow + 0.16, phase, ha="center", va="bottom", fontsize=10.5,
                color=col, fontweight="semibold")
        ax.text((a + b) / 2, y_arrow - 0.2, what, ha="center", va="top", fontsize=10,
                color=MUTED, linespacing=1.2)

    ax.text(xs[1] + side / 2, top - side - 0.62, "__syncthreads() between the phases",
            ha="center", va="top", fontsize=10.5, color=AMBER, fontweight="semibold")
    ax.text(xs[1] + side / 2, top - side - 1.02, "column w was written by 32 different warps",
            ha="center", va="top", fontsize=10, color=AMBER)
    _finish(
        fig,
        "06-tiled-transpose.svg",
        "The tiled transpose for one block, drawn 8 × 8 for a 32 × 32 tile. Warp w stores "
        "row w of the input tile in row w of tile; after the barrier it reads column w of tile and "
        "writes it as row w of the output tile. Global memory is only touched a row at a time, so every "
        "warp's reads and writes are 32 consecutive floats. The barrier is needed because column w "
        "holds one element from each of the 32 warps.",
    )


def _bank_colour(bank: int) -> str:
    h = (bank / 32.0) % 1.0
    return to_hex(colorsys.hls_to_rgb(h, 0.84, 0.5))


def fig_banks() -> None:
    """A column read of tile[32][32] hits one bank; of tile[32][33] all 32."""
    col = 5
    gap = 6.0
    offs = (0.0, 33.0 + gap)
    fig, ax = canvas((-1.0, offs[1] + 34.5), (-6.4, 36.2), pad_in=(0.1, 0.1, 0.0, 0.06))
    for x_off, pitch, title, verdict, vcol in (
        (offs[0], 32, "float tile[32][32]", "32-way conflict: 32 passes", AMBER),
        (offs[1], 33, "float tile[32][33]", "conflict-free: 1 pass", TEAL),
    ):
        for i in range(32):
            for j in range(pitch):
                bank = (pitch * i + j) % 32
                pad = j >= 32
                ax.add_patch(mpatches.Rectangle(
                    (x_off + j, 31 - i), 1, 1, linewidth=0.2, edgecolor="white",
                    facecolor="#e2e8f0" if pad else _bank_colour(bank),
                    hatch="////" if pad else None))
        ax.add_patch(mpatches.Rectangle((x_off + col, 0), 1, 32, linewidth=1.8, edgecolor=INK,
                                        facecolor="none", zorder=4))
        for i in range(32):
            ax.plot([x_off + col, x_off + col + 1], [i, i], color=INK, linewidth=0.5, zorder=4)
        ax.text(x_off, 34.6, title, ha="left", va="bottom", fontsize=11.5, color=INK,
                fontweight="semibold", family="monospace")
        ax.text(x_off + col + 0.5, 32.3, "column 5", ha="center", va="bottom", fontsize=10,
                color=INK)
        ax.text(x_off + 16, -1.4, verdict, ha="center", va="top", fontsize=11, color=vcol,
                fontweight="semibold")
        sub = ("all 32 words in bank 5" if pitch == 32
               else "one word in each of the 32 banks")
        ax.text(x_off + 16, -3.9, sub, ha="center", va="top", fontsize=10, color=MUTED)
        if pitch == 33:
            ax.text(x_off + 32.5, 32.3, "pad", ha="center", va="bottom", fontsize=10,
                    color=MUTED)
    _finish(
        fig,
        "06-banks.svg",
        "Each cell is one 32-bit word of a shared-memory tile, coloured by its bank, (word index) mod "
        "32; the column a warp reads in phase 2 is outlined. With rows of 32 words every column is a "
        "single bank. With rows of 33, each row starts one bank later than the row above, the banks run "
        "diagonally, and a column crosses every bank once. Hatched: padding.",
    )


def fig_transpose_bandwidth() -> None:
    """Measured transpose bandwidth, and probe time per read against predicted conflict ways."""
    data = load_data("06_transpose.json")

    def med(key):
        v = sorted(data[key])
        return v[len(v) // 2]

    names = ["plain\ncopy", "naive", "tiled\n[32][32]", "padded\n[32][33]"]
    vals = [med("copy_tiled_shape"), med("naive"), med("tiled"), med("padded")]
    colours = [REF_BAR, AMBER, VIOLET, TEAL]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.5),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    bars = ax1.bar(range(4), vals, color=colours, width=0.64)
    for k, (b, v) in enumerate(zip(bars, vals)):
        x = b.get_x() + b.get_width() / 2
        ax1.text(x, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=11, color=INK,
                 fontweight="semibold")
        if k:
            ax1.text(x, v - 12, f"{100 * v / vals[0]:.0f}%", ha="center", va="top",
                     fontsize=10, color="white")
    ax1.set_xticks(range(4), names)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylim(0, 440)
    ax1.set_yticks([0, 100, 200, 300, 400])
    ax1.set_ylabel("bandwidth (GB/s)")
    ax1.set_title("Transpose, 8192 × 8192 floats")
    ax1.grid(axis="x", visible=False)

    strides = data["probe_stride"]
    rel = data["probe_relative"]

    def ways(s):
        banks = {}
        for w in {(lane * s) % 2048 for lane in range(32)}:
            banks[w % 32] = banks.get(w % 32, 0) + 1
        return max(banks.values())

    pred = [ways(s) for s in strides]
    ax2.plot([0.8, 40], [0.8, 40], color=MODEL, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    ax2.text(1.35, 3.2, "time = ways", color=MODEL, fontsize=10, rotation=45,
             rotation_mode="anchor", ha="left", va="bottom")
    ax2.plot(pred, rel, "o", color=VIOLET, markersize=7, zorder=3)
    labels = {}
    for s, p in zip(strides, pred):
        labels.setdefault(p, []).append(s)
    for p, ss in labels.items():
        r = max(rv for sv, rv in zip(strides, rel) if sv in ss)
        text = "stride " + ", ".join(str(s) for s in sorted(ss))
        if p == 1:   # the bottom-left point: the label would sit on the axis
            ax2.text(1.5, 1.02, text, fontsize=9.5, color=MUTED, va="bottom")
        else:
            ax2.text(p * 1.16, r * 0.86, text, fontsize=9.5, color=MUTED, va="top")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32]
    ax2.set_xticks(ticks, [str(t) for t in ticks])
    ax2.set_yticks(ticks, [str(t) for t in ticks])
    ax2.minorticks_off()
    ax2.set_xlim(0.8, 64)
    ax2.set_ylim(0.8, 45)
    ax2.set_xlabel("conflict ways (bank model)")
    ax2.set_ylabel("time per read (× stride 1)")
    ax2.set_title("Shared-memory probe")
    _finish(
        fig,
        "06-transpose-bandwidth.svg",
        "Reference RTX 2070 SUPER, median of three timings; percentages are of the plain copy. Left: "
        "the tiled kernel coalesces both sides of the transpose but gains little, because every phase-2 "
        "read is a 32-way bank conflict; one float of padding per row nearly doubles it. Right: every "
        "lane reads word (lane × stride) repeatedly; the time per read equals the predicted "
        "number of passes.",
    )


FIGURES = [fig_tiled_transpose, fig_banks, fig_transpose_bandwidth]
