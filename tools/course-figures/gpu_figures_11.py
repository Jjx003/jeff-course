"""Figures for module 11, performance reasoning and the roofline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from gpu_fundamentals_figures import (
    AMBER, FIG_W, INK, MUTED, REF, REF_BAR, SLATE, SOFTGREY, TEAL, VIOLET, Diagram, _finish,
    label_bars, load_data,
)


def _by_name(data):
    return {r["name"]: r for r in data["results"]}


def fig_roofline() -> None:
    """Every FLOP-doing course kernel on the reference card's roofline."""
    data = load_data("11_roofline.json")
    r = _by_name(data)
    peak, bw = data["peak_gflops"], data["peak_gbps"]
    copy_bw = r["device copy"]["ideal_gbps"]

    fig, ax = plt.subplots(figsize=(FIG_W, 4.7))
    ax.set_xscale("log")
    ax.set_yscale("log")
    x = np.logspace(np.log10(0.03), np.log10(3000), 400)
    ax.plot(x, np.minimum(peak, bw * x), color=INK, lw=2.0, zorder=3)
    ridge = peak / bw
    xc = x[x <= peak / copy_bw]
    ax.plot(xc, copy_bw * xc, color=REF, lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.axvline(ridge, color=SOFTGREY, lw=0.9, ls=(0, (2, 3)), zorder=1)

    ax.set_xlim(0.03, 3000)
    ax.set_ylim(20, 20000)
    # Rotate the roof labels to the on-screen slope of a line of slope 1.
    fig.canvas.draw()
    p0 = ax.transData.transform((1.0, 100.0))
    p1 = ax.transData.transform((10.0, 1000.0))
    angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(2.2, bw * 2.2 * 1.35, f"DRAM {bw} GB/s", rotation=angle,
            rotation_mode="anchor", fontsize=10.5, color=INK, ha="left", va="bottom")
    ax.text(2.4, 46, f"dashed: a measured copy, {copy_bw:.0f} GB/s", fontsize=10, color=REF,
            ha="left", va="center")
    ax.text(1800, peak * 1.14, "FP32 peak 9.1 TFLOP/s", fontsize=10.5, color=INK,
            ha="right", va="bottom")
    ax.text(ridge * 1.1, 24, f"ridge, {ridge:.0f} FLOP/B", fontsize=10, color=MUTED,
            ha="left", va="bottom")

    def dot(name, color, marker="o", filled=True, size=52):
        p = r[name]
        ax.scatter([p["intensity"]], [p["gflops"]], s=size, marker=marker, zorder=5,
                   facecolor=color if filled else "white", edgecolor=color, linewidth=1.4)
        return p["intensity"], p["gflops"]

    def label(xy, text, dx, dy, ha="left", color=INK):
        ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=10.5, color=color)

    label(dot("SAXPY", VIOLET), "SAXPY (02)", -9, 9, ha="right", color=VIOLET)
    label(dot("reduction (sum)", VIOLET, marker="s"), "reduction (08)", 8, -9, color=VIOLET)
    xy_u = dot("softmax, unfused (5 CuPy ops)", VIOLET, marker="D", size=44)
    label(xy_u, "softmax, unfused (09)", 4, -18, ha="left", color=VIOLET)
    xy_f = dot("softmax, fused", VIOLET, marker="D", size=44)
    label(xy_f, "fused (09)", 8, -2, color=VIOLET)
    ax.annotate("", xy_f, xytext=xy_u, arrowprops=dict(arrowstyle="-|>", color=VIOLET,
                                                        lw=1.1, shrinkA=6, shrinkB=6))

    for name, load_ai, text, dy in (("matmul naive, n=2048", 0.25, "naive matmul (10)", -3),
                                     ("matmul tiled 16, n=2048", 4.0, "tiled matmul (10)", 3)):
        xy = dot(name, TEAL)
        ax.scatter([load_ai], [xy[1]], s=52, marker="o", facecolor="white", edgecolor=TEAL,
                   linewidth=1.5, zorder=5)
        ax.plot([load_ai, xy[0]], [xy[1], xy[1]], color=TEAL, lw=1.0, ls=(0, (1, 2)), zorder=4)
        label(xy, text, 8, dy, color=TEAL)
    ax.annotate("same speed,\ncounted at\nthe loads", (0.25, r["matmul naive, n=2048"]["gflops"]),
                xytext=(0, 11), textcoords="offset points", ha="center", va="bottom",
                fontsize=10, color=TEAL, linespacing=1.15)

    label(dot("cuBLAS SGEMM, n=1024", REF_BAR), "cuBLAS n=1024", -9, 0, ha="right", color=SLATE)
    label(dot("cuBLAS SGEMM, n=4096", REF_BAR), "cuBLAS n=4096", -9, 5, ha="right", color=SLATE)

    ax.set_xlabel("arithmetic intensity (FLOP per byte of ideal DRAM traffic)")
    ax.set_ylabel("GFLOP/s (measured)")
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
    ax.set_yticks([100, 1000, 10000])
    ax.set_yticklabels(["100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.grid(True, which="major", color="#eef2f6")

    _finish(
        fig, "11-roofline.svg",
        "The reference RTX 2070 SUPER's roofline with this course's kernels, measured (violet, teal). "
        "Filled teal: matmul at its ideal intensity. Hollow teal: the same speeds at the intensity their "
        "load instructions imply; the naive one sits above the DRAM roof, so caches serve most of its "
        "loads. Grey: cuBLAS on the same card, measured with the library installed separately.",
    )


def fig_bandwidth() -> None:
    """Achieved bandwidth of every memory-bound course kernel."""
    data = load_data("11_roofline.json")
    r = _by_name(data)
    rows = [
        ("device copy (CuPy)", "device copy", REF_BAR),
        ("SAXPY (02)", "SAXPY", VIOLET),
        ("strided gather, stride 1 (05)", "strided gather, stride 1", VIOLET),
        ("strided gather, stride 8 (05)", "strided gather, stride 8", AMBER),
        ("strided gather, stride 32 (05)", "strided gather, stride 32", AMBER),
        ("transpose, naive (06)", "transpose, naive", AMBER),
        ("transpose, tiled + padded (06)", "transpose, tiled + padded", VIOLET),
        ("reduction (08)", "reduction (sum)", VIOLET),
        ("softmax, unfused, 32 B/element (09)", "softmax, unfused (5 CuPy ops)", VIOLET),
        ("softmax, fused, 8 B/element (09)", "softmax, fused", VIOLET),
    ]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    ys = list(range(len(rows)))[::-1]
    vals = [r[key]["ideal_gbps"] for _, key, _ in rows]
    ax.barh(ys, vals, height=0.66, color=[c for _, _, c in rows], zorder=2)
    label_bars(ax, ys, vals, lambda v: f"{v:.0f}", pad=5)
    ax.axvline(data["peak_gbps"], color=REF, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(data["peak_gbps"] + 6, ys[0], "448\nspec", ha="left", va="center",
            fontsize=10, color=REF)
    ax.text(200, (ys[3] + ys[5]) / 2, "these fetch more bytes\nthan they are credited with",
            ha="left", va="center", fontsize=10, color=AMBER, linespacing=1.25)
    ax.set_yticks(ys)
    ax.set_yticklabels([row[0] for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 500)
    ax.set_xlabel("GB/s of ideal traffic (each input read once, each output written once)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    _finish(
        fig, "11-bandwidth.svg",
        "Memory-bound kernels, measured on the reference card. Bandwidth counts only the bytes each "
        "kernel must move, so a kernel that moves extra bytes (amber: strided, naive transpose) scores "
        "lower. The unfused softmax is credited with all 32 bytes per element its five kernels move: "
        "each kernel runs at full speed, but the job moves four times the bytes of the fused one.",
    )


def fig_register_tiling() -> None:
    """The tiling hierarchy of a fast SGEMM, from grid to one thread's registers."""
    d = Diagram(64)
    items = [
        ("grid: C cut into 128 × 128 block tiles", "one thread block per tile", "op"),
        ("block tile: A and B panels in shared memory",
         "128 × 8 of A and 8 × 128 of B per step", "op"),
        ("warp tile: 32 × 64 of the block's outputs", "8 warps cover the 128 × 128 tile",
         "op"),
        ("thread tile: 8 × 8 outputs in registers",
         "per k: 8 + 8 shared loads feed 64 FMAs", "key"),
    ]
    nodes = d.column(33, 64, items, gap=5.2, w=66, h=12)
    d.note(70, nodes[0].y, "reuse from global\nmemory: 128 per load", ha="left", scale=0.9)
    d.note(70, nodes[1].y, "shared memory holds\n8 KB per step", ha="left", scale=0.9)
    d.note(70, nodes[3].y, "each value loaded from\nshared memory feeds\n8 FMAs (module 10: 1)", ha="left",
           scale=0.9, color=VIOLET)
    d.finish(
        "11-register-tiling.svg",
        "The tiling hierarchy of a fast FP32 matrix multiply (the sizes are typical, not cuBLAS's exact "
        "choices). Each level reuses what the level above delivered: global loads are reused across the "
        "block tile, shared-memory loads across each thread's 8 × 8 tile of accumulators in "
        "registers.",
    )


FIGURES = [fig_roofline, fig_bandwidth, fig_register_tiling]
