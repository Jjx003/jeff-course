"""Figures for module 09, fused softmax."""

from __future__ import annotations

import matplotlib.pyplot as plt

from gpu_fundamentals_figures import (
    AMBER, FIG_W, INK, REF, SLATE, SOFTGREY, TEAL, VIOLET, Diagram, _finish, load_data,
)


def fig_softmax_traffic() -> None:
    """Five CuPy kernels versus one fused kernel, in DRAM bytes per element."""
    d = Diagram(60)

    d.note(2, 60, "Unfused: five CuPy kernels, each a full trip through DRAM",
           va="top", scale=0.9, color=INK)
    d.note(98, 60, "32 B per element", ha="right", va="top", scale=1.0, color=AMBER)
    steps = [
        ("x.max", "read 4"),
        ("x - m", "read 4, write 4"),
        ("exp", "read 4, write 4"),
        (".sum", "read 4"),
        ("e / s", "read 4, write 4"),
    ]
    boxes = d.row(45.5, 2, [(a, b, "op") for a, b in steps], w=17.2, h=12, gap=2.5)
    d.span(2, 98, 29, h=5, kind="inert", label="DRAM")
    for b in boxes:
        d.arrow(b.bottom, (b.x, 31.5), color=SOFTGREY)

    d.note(2, 20, "Fused: one block per row, one kernel", va="top", scale=0.9, color=INK)
    d.note(98, 20, "8 B per element", ha="right", va="top", scale=1.0, color=VIOLET)
    fused = d.box(50, 6.5, "softmax_rows", w=46, h=12, kind="key",
                  sub="read 4 (row stays in cache), write 4")
    d.span(2, 22, 6.5, h=5, kind="inert", label="DRAM")
    d.span(78, 98, 6.5, h=5, kind="inert", label="DRAM")
    d.arrow((22, 6.5), fused.left, color=VIOLET, width=1.4)
    d.arrow(fused.right, (78, 6.5), color=VIOLET, width=1.4)

    d.finish(
        "09-softmax-traffic.svg",
        "The unfused softmax is five kernels; each reads a full-size array from DRAM and three also "
        "write one, 8 float trips (32 bytes) per element in all. The row max and row sum are one float "
        "per row and do not count. The fused kernel reads each row once and writes it once, 8 bytes per "
        "element, so if both run at full bandwidth the fused one should be 4 times faster.",
    )


def fig_softmax_measured() -> None:
    """Effective bandwidth of four softmax implementations over row length."""
    data = load_data("09_softmax.json")
    n = data["elements"]
    shapes = data["shapes"]
    cols = [s["cols"] for s in shapes]

    def gbps(key):
        return [8 * n / (sorted(s[key])[1] / 1e3) / 1e9 for s in shapes]

    copy = 8 * n / (sorted(data["copy_ms"])[1] / 1e3) / 1e9
    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    # (key, label, colour, marker, width, label position (x, y, ha, va))
    series = [
        ("unfused_ms", "unfused, 5 CuPy kernels", AMBER, "s", 1.8),
        ("fused_ms", "fused, three sweeps (the lab)", VIOLET, "o", 2.8),
        ("online_ms", "fused, online (two sweeps)", TEAL, "^", 1.8),
        ("warp_row_ms", "one warp per row", SLATE, "D", 1.8),
    ]
    ys = {}
    for key, label, color, marker, lw in series:
        ys[key] = gbps(key)
        ax.plot(cols, ys[key], color=color, marker=marker, markersize=6 if lw < 2 else 7,
                linewidth=lw, zorder=4 if key == "fused_ms" else 3)
    ax.axhline(copy, color=REF, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
    ax.text(cols[-1], copy + 12, f"plain copy, {copy:.0f} GB/s", ha="right",
            va="bottom", fontsize=10, color=REF)

    # Direct labels, each placed where its own line has room.
    ax.text(cols[-1], ys["unfused_ms"][-1] - 14, "unfused, 5 CuPy kernels", color=AMBER,
            fontsize=10.5, fontweight="semibold", ha="right", va="top")
    ax.text(cols[-1], ys["online_ms"][-1] + 14, "online, two sweeps", color=TEAL,
            fontsize=10.5, fontweight="semibold", ha="right", va="bottom")
    ax.text(1024, copy + 14, "the lab (three sweeps)", color=VIOLET,
            fontsize=10.5, fontweight="semibold", ha="center", va="bottom")
    ax.text(118, copy + 14, "one warp per row", color=SLATE,
            fontsize=10.5, fontweight="semibold", ha="left", va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_xticks(cols)
    ax.set_xticklabels([f"{c // 1024}k" if c >= 1024 else str(c) for c in cols])
    ax.minorticks_off()
    ax.set_xlim(100, 90000)
    ax.set_ylim(0, 470)
    ax.set_xlabel("row length (columns); every matrix is 16M floats, 64 MB")
    ax.set_ylabel("GB/s, counting 8 B per element")
    ax.grid(axis="x", visible=False)
    _finish(
        fig, "09-softmax-measured.svg",
        "Measured on the reference RTX 2070 SUPER. Unfused runs at a quarter of copy speed at every row "
        "length, as its 32 bytes per element predict. The lab's kernel comes within 8% of the copy line "
        "at 1,024 columns; longer rows overflow L2, so its later sweeps return to DRAM (the online "
        "version sweeps twice, not three times). In short rows each thread has one element or none, so "
        "the block's two barrier-separated reductions dominate; one warp per row needs no barriers.",
    )


FIGURES = [fig_softmax_traffic, fig_softmax_measured]
