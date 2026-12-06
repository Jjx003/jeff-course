"""Module 5 figures: warp addresses to sectors, and the measured stride sweep."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from gpu_fundamentals_figures import (
    AMBER,
    FIG_W,
    INK,
    MODEL,
    MUTED,
    REF,
    TEAL,
    VIOLET,
    VIOLET_FILL,
    _finish,
    canvas,
    load_data,
)


def fig_warp_sectors() -> None:
    """One warp's 32 float loads at stride 1, 2 and 8, drawn over the sectors they touch."""
    rows = [
        (1, "contiguous (stride 1)", "4 sectors, 100% used", TEAL),
        (2, "stride 2", "8 sectors, 50% used", AMBER),
        (8, "stride 8", "32 sectors, 12.5% used", AMBER),
    ]
    # 128 floats per line, so one float is wide enough to see; the 256 floats
    # of the stride-8 row wrap onto two lines of 16 sectors each.
    per_line = 128
    strip = 6.0                      # strip height, in float widths
    head_h, lane_h, gap = 5.0, 4.6, 4.0
    fig, ax = canvas((-0.5, 128.5), (0.0, 76.0), pad_in=(0.14, 0.14, 0.0, 0.16))
    y_head = 76.0
    for s, name, verdict, vcol in rows:
        head = ax.text(0, y_head, name, ha="left", va="top", fontsize=11, color=INK,
                       fontweight="semibold")
        ax.annotate(verdict, xy=(1, 0.5), xycoords=head, xytext=(10, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=11,
                    color=vcol, fontweight="semibold")
        used = {s * lane for lane in range(32)}
        n_floats = 32 * s
        n_lines = (n_floats + per_line - 1) // per_line
        y = y_head - head_h
        for line in range(n_lines):
            y -= lane_h + strip                 # bottom of this line's strip
            first = line * per_line
            for k in range(first // 8, min(n_floats, first + per_line) // 8):
                x0 = k * 8 - first
                for j in range(8):
                    ax.add_patch(mpatches.Rectangle(
                        (x0 + j, y), 1.0, strip, linewidth=0.3, edgecolor="white",
                        facecolor=VIOLET if k * 8 + j in used else VIOLET_FILL))
                ax.add_patch(mpatches.Rectangle((x0, y), 8, strip, linewidth=0.9,
                                                edgecolor=INK, facecolor="none"))
            lanes = [lane for lane in ((0, 31) if s < 8 else (0, 1, 15, 16, 31))
                     if first <= s * lane < first + per_line]
            for lane in lanes:
                label = f"lane {lane}" if (lane == 0 and s < 8) else str(lane)
                ax.text(s * lane - first + 0.5, y + strip + 0.9, label,
                        ha="left" if label.startswith("lane") else "center",
                        va="bottom", fontsize=9.5, color=VIOLET)
        y_head = y - gap

    # Key, as a row of drawn swatches rather than a boxed legend.
    ky = 3.2
    items = [
        (VIOLET, "none", "a float a lane asked for"),
        (VIOLET_FILL, "none", "fetched, never used"),
        ("none", INK, "one 32-byte sector (8 floats)"),
    ]
    x = 0.0
    for face, edge, text in items:
        ax.add_patch(mpatches.Rectangle((x, ky - 1.6), 6, 3.2, facecolor=face,
                                        edgecolor=edge if edge != "none" else face,
                                        linewidth=1.0))
        t = ax.text(x + 8, ky, text, ha="left", va="center", fontsize=10, color=MUTED)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        x = bb.x1 + 5
    _finish(
        fig,
        "05-warp-sectors.svg",
        "One warp's 32 float loads (lane l reads float s × l), drawn over the 32-byte sectors the "
        "memory system must fetch to serve them. Contiguous loads fill 4 sectors exactly. At stride 2 "
        "the same 128 useful bytes need 8 sectors; at stride 8 every lane has a sector to itself, 32 "
        "sectors for 128 bytes, and larger strides cost no more.",
    )


def fig_stride_sweep() -> None:
    """Measured useful bandwidth of the strided gather against the sector and 64-byte models."""
    data = load_data("05_stride_sweep.json")
    strides = data["stride"]
    med, lo, hi = data["gather_median"], data["gather_min"], data["gather_max"]
    copy = sorted(data["copy_gbps"])[len(data["copy_gbps"]) // 2]

    def sectors(s: int, piece: int) -> int:
        return len({(4 * s * lane) // piece for lane in range(32)})

    model32 = [copy * 8 / (4 + sectors(s, 32)) for s in strides]
    model64 = [copy * 8 / (4 + 2 * sectors(s, 64)) for s in strides]

    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    ax.fill_between(strides, lo, hi, color=VIOLET, alpha=0.18, linewidth=0)
    ax.plot(strides, model32, color=MODEL, linewidth=1.6, zorder=2)
    ax.plot(strides, model64, color=AMBER, linewidth=1.8, linestyle=(0, (5, 3)), zorder=2)
    ax.plot(strides, med, "o", color=VIOLET, markersize=5.5, zorder=3)
    ax.axhline(copy, color=REF, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(32, copy + 10, f"plain copy, same runs: {copy:.0f} GB/s", ha="right", va="bottom",
            color=REF, fontsize=10)

    ax.text(5.6, 205, "measured, median of 5 sweeps", color=VIOLET, fontsize=10.5,
            fontweight="semibold", ha="left", va="center")
    ax.text(32, model32[-1] + 9, "sector model: from stride 8 each lane has its own sector",
            color=MODEL, fontsize=10, ha="right", va="bottom")
    ax.text(32, model64[-1] - 11, "64-byte model (dashed): the measurement keeps falling to 46",
            color=AMBER, fontsize=10, ha="right", va="top")

    ax.set_xlim(0, 33)
    ax.set_ylim(0, 440)
    ax.set_xticks([1, 2, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_xlabel("stride s (floats between neighbouring lanes' reads)")
    ax.set_ylabel("useful bandwidth (GB/s)")
    ax.grid(axis="x", visible=False)
    _finish(
        fig,
        "05-stride-sweep.svg",
        "The gather out[i] = in[(i*s) % n] on 32M floats, reference RTX 2070 SUPER; the five sweeps "
        "agreed to within the size of the dots. Charging each element 4 written bytes plus its share of "
        "its warp's sectors predicts the measurement to within a few percent up to stride 8. Counting in "
        "64-byte pieces instead fits every stride; that is a fitted model, not a documented property of "
        "the card.",
    )


FIGURES = [fig_warp_sectors, fig_stride_sweep]
