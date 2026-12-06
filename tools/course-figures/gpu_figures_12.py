"""Module 12 figures: the transfer size sweep, the stream pipeline, launch costs.

The sweep and the launch-cost bars plot gpu_data/12_*.json, written by
gpu_data/measure_12.py on the reference RTX 2070 SUPER. The pipeline timeline
is a schedule drawn to the measured stage times of that same run.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from gpu_fundamentals_figures import (AMBER, FIG_W, INK, MODEL, MUTED, REF, SOFTGREY, TEAL,
                                      VIOLET, Diagram, _finish, label_bars, load_data)

PCIE3_X16_GBPS = 8e9 * 16 * (128 / 130) / 8 / 1e9   # 15.75


def _size_label(b: int) -> str:
    if b >= 1 << 20:
        return f"{b >> 20} MB"
    return f"{b >> 10} KB"


def fig_transfer_sweep() -> None:
    d = load_data("12_transfers.json")
    sizes = np.array(d["sizes"], float)

    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    styles = [
        ("pinned_h2d", TEAL, "-"),
        ("pinned_d2h", TEAL, (0, (4, 2.5))),
        ("pageable_h2d", AMBER, "-"),
        ("pageable_d2h", AMBER, (0, (4, 2.5))),
    ]
    ends = {}
    for key, color, ls in styles:
        gbps = sizes / np.array(d[f"{key}_s"]) / 1e9
        ends[key] = gbps[-1]
        ax.plot(sizes, gbps, linestyle=ls, color=color, lw=2.0, marker="o", ms=3.5)

    # The fitted model for pinned host-to-device: a fixed cost plus bytes / B.
    fit = d["pinned_h2d_fit"]
    t0, bw = fit["t0_us"] * 1e-6, fit["bandwidth_GBps"] * 1e9
    xs = np.geomspace(sizes[0], sizes[-1], 200)
    ax.plot(xs, xs / (t0 + xs / bw) / 1e9, linestyle=(0, (1, 1.6)), color=MODEL, lw=1.7,
            zorder=5)
    half = t0 * bw
    ax.plot([half], [bw / 2 / 1e9], "o", color=MODEL, ms=8, mfc="white", mew=1.6, zorder=6)
    ax.annotate(f"half of full speed at\nt0 × B = {half / 1024:.0f} KB",
                xy=(half, bw / 2 / 1e9), xytext=(half * 5, bw / 2 / 1e9 * 0.3),
                fontsize=10.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.9, shrinkB=5))

    ax.axhline(PCIE3_X16_GBPS, color=REF, lw=1.1, ls="-.")
    ax.text(sizes[0], PCIE3_X16_GBPS * 1.1,
            f"PCIe 3.0 x16 link rate after encoding: {PCIE3_X16_GBPS:.2f} GB/s",
            fontsize=10, color=REF, va="bottom")

    # Colour names the memory kind, directly at the right end of each pair.
    right = sizes[-1] * 1.25
    ax.text(right, (ends["pinned_h2d"] * ends["pinned_d2h"]) ** 0.5, "pinned", color=TEAL,
            fontsize=11, fontweight="semibold", va="center", ha="left")
    ax.text(right, (ends["pageable_h2d"] * ends["pageable_d2h"]) ** 0.5, "pageable",
            color=AMBER, fontsize=11, fontweight="semibold", va="center", ha="left")
    # Line style names the direction, and the dotted line is the model.
    key = [Line2D([], [], color=MUTED, lw=2.0, ls="-"),
           Line2D([], [], color=MUTED, lw=2.0, ls=(0, (4, 2.5))),
           Line2D([], [], color=MODEL, lw=1.7, ls=(0, (1, 1.6)))]
    ax.legend(key, ["host to device", "device to host",
                    f"model: {fit['t0_us']:.0f} µs + bytes / {fit['bandwidth_GBps']:.1f} GB/s"],
              loc="lower right", handlelength=2.4, fontsize=10, labelcolor=MUTED)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [4096 << k for k in range(0, 17, 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([_size_label(t) for t in ticks])
    ax.set_yticks([0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_ylim(0.08, 30)
    ax.set_xlim(sizes[0] / 1.4, sizes[-1] * 5.5)
    ax.set_xlabel("bytes per copy")
    ax.set_ylabel("effective GB/s (bytes / wall time)")

    _finish(
        fig, "12-transfer-sweep.svg",
        "Measured on the reference RTX 2070 SUPER (PCIe 3.0 x16, Windows): one CuPy copy of each size, "
        "synchronized, median of many. Small copies are all fixed cost (about 30 µs each, so 4 KB "
        "moves at 0.14 GB/s); only past a few MB does the link rate show. Pinned memory reaches about "
        "12 GB/s; pageable memory a little over half that, because the driver first copies it into a "
        "pinned buffer.",
    )


def fig_stream_pipeline() -> None:
    o = load_data("12_overlap.json")
    h2d, comp, d2h = (o["h2d_s"] * 1e3, o["compute_s"] * 1e3, o["d2h_s"] * 1e3)
    serial_meas = o["serial_s"] * 1e3
    runs = {(r["streams"], r["chunks"]): r["s"] * 1e3 for r in o["runs"]}
    piped_meas = runs[(3, 3)]

    SPAN_MS = 70.0
    T0, T1 = 22.0, 98.0

    def t(ms: float) -> float:
        return T0 + ms / SPAN_MS * (T1 - T0)

    d = Diagram(72)
    lanes = ("copy in (H2D)", "kernel (SMs)", "copy out (D2H)")

    # Serial: one stream, whole array per stage.
    d.note(0, 72, f"One stream: copy all, compute all, copy all back "
                  f"(measured {serial_meas:.0f} ms)", color=INK, va="top", scale=0.9)
    ys = (62, 55.5, 49)
    for y, name in zip(ys, lanes):
        d.lane(y, name, x=20.5)
    d.span(t(0), t(h2d), ys[0], kind="op", label="all 256 MB in")
    d.span(t(h2d), t(h2d + comp), ys[1], kind="op", label="kernel on all")
    serial_end = h2d + comp + d2h
    d.span(t(h2d + comp), t(serial_end), ys[2], kind="op", label="all 256 MB out")

    # Pipelined: three chunks, one per stream; an ideal schedule from the
    # measured per-stage times.
    k = 3
    a, b, c = h2d / k, comp / k, d2h / k
    kinds = ("key", "alt", "warn")
    in_end, k_end, out_end = [], [], []
    for i in range(k):
        s_in = i * a
        in_end.append(s_in + a)
        s_k = max(in_end[i], k_end[i - 1] if i else 0.0)
        k_end.append(s_k + b)
        s_out = max(k_end[i], out_end[i - 1] if i else 0.0)
        out_end.append(s_out + c)
    ideal = out_end[-1]

    d.note(0, 40, f"Three streams, one chunk each (ideal {ideal:.0f} ms, "
                  f"measured {piped_meas:.0f} ms)",
           color=INK, va="top", scale=0.9)
    ys2 = (30, 23.5, 17)
    for y, name in zip(ys2, lanes):
        d.lane(y, name, x=20.5)
    for i in range(k):
        d.span(t(i * a), t(in_end[i]), ys2[0], kind=kinds[i], label=str(i + 1))
        d.span(t(k_end[i] - b), t(k_end[i]), ys2[1], kind=kinds[i], label=str(i + 1))
        d.span(t(out_end[i] - c), t(out_end[i]), ys2[2], kind=kinds[i], label=str(i + 1))

    # Where each schedule ends: the figure's one number, read off the axis.
    for end, top, bottom in ((serial_end, ys[0] + 3.2, 7.5), (ideal, ys2[0] + 3.2, 7.5)):
        d.ax.plot([t(end)] * 2, [bottom, top], color=VIOLET, lw=1.0, ls=(0, (2, 2)), zorder=1)
    d.note(t(ideal) + 1.2, ys2[0], f"done at {ideal:.0f} ms", color=VIOLET, scale=0.9)

    d.scale(T0, T1, 7.5, [(t(ms), f"{ms:.0f}") for ms in (0, 10, 20, 30, 40, 50, 60, 70)],
            label="time (ms)")
    d.note(t(serial_end) - 1.2, ys[0], f"done at {serial_end:.0f} ms", ha="right",
           color=VIOLET, scale=0.9)

    d.finish(
        "12-stream-pipeline.svg",
        "Stage lengths measured on the reference card, 256 MB each way: about 21-23 ms per stage. Bars "
        "are numbered by chunk; chunk k runs on stream k. On separate streams, chunk 2 copies in while "
        "chunk 1 computes: copy engines and SMs are separate hardware. The measured run is slower than "
        "this ideal because copies in opposite directions share the link: together they took about 33 "
        "ms, not 23.",
    )


def fig_launch_costs() -> None:
    L = load_data("12_launch.json")
    chain = {r["n"]: r for r in L["chain"]}

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(FIG_W, 5.2),
                                  gridspec_kw={"height_ratios": [1.0, 1.15]})
    # Placed by hand: tight_layout cannot see the group headings, which sit
    # in the tick-label column.
    fig.subplots_adjust(left=0.375, right=0.965, top=0.93, bottom=0.1, hspace=0.62)
    fig._gpu_fixed = True

    rows = [
        ("kernel inside a CUDA graph (GPU time)", L["graph_100_empty_per_kernel_us"], TEAL),
        ("async kernel launch (host side)", L["async_launch_host_us"], TEAL),
        ("CuPy in-place op, x *= a", L["cupy_inplace_op_host_us"], SOFTGREY),
        ("CuPy op making a new array, x * a", L["cupy_new_array_op_host_us"], SOFTGREY),
        ("launch, then synchronize", L["launch_sync_roundtrip_us"], AMBER),
        ("read one float back, float(x[0])", L["scalar_readback_us"], AMBER),
    ]
    y = list(np.arange(len(rows))[::-1])
    vals = [v for _, v, _ in rows]
    ax.barh(y, vals, color=[c for _, _, c in rows], height=0.66)
    label_bars(ax, y, vals, lambda v: f"{v:.1f} µs", pad=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 36)
    ax.set_xlabel("microseconds per call")
    ax.set_title("What one call costs", x=-0.6, ha="left")
    ax.text(22, 4.5, "nothing waits", color=TEAL, fontsize=10.5, fontweight="semibold",
            va="center")
    ax.text(22, 3.5, "the host waits for the GPU", color=AMBER, fontsize=10.5,
            fontweight="semibold", va="center")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    names = ["10 launches", "10 launches as one graph", "1 fused kernel"]
    keys = ["ten_launches_us", "graph_us", "fused_us"]
    cols = [AMBER, TEAL, VIOLET]
    groups = [(1024, "n = 1,024 (4 KB)"), (1 << 22, "n = 4,194,304 (16 MB)")]
    pos, vals, colors, labels, heads = [], [], [], [], []
    base = 8.0
    for n, head in groups:
        heads.append((base, head))
        for j, (lab, key, col) in enumerate(zip(names, keys, cols)):
            pos.append(base - 1 - j)
            vals.append(chain[n][key])
            colors.append(col)
            labels.append(lab)
        base -= 4.6
    ax2.barh(pos, vals, color=colors, height=0.72)
    for p, v in zip(pos, vals):
        ax2.text(v * 1.12, p, f"{v:.0f} µs" if v >= 10 else f"{v:.1f} µs",
                 va="center", fontsize=10.5, color=INK)
    ax2.set_yticks(pos)
    ax2.set_yticklabels(labels)
    ax2.tick_params(axis="y", length=0)
    trans = blended_transform_factory(ax2.transAxes, ax2.transData)
    for yy, head in heads:
        ax2.text(-0.02, yy - 0.15, head, transform=trans, ha="right", va="center",
                 fontsize=10.5, color=INK, fontweight="semibold")
    ax2.set_xscale("log")
    ax2.set_xlim(1, 3000)
    ax2.set_xticks([1, 10, 100, 1000])
    ax2.set_xticklabels(["1 µs", "10 µs", "100 µs", "1 ms"])
    ax2.minorticks_off()
    ax2.set_ylim(min(pos) - 0.7, max(pos) + 1.6)
    ax2.set_xlabel("time for all ten steps, from GPU events (log scale)")
    ax2.set_title("Ten steps of x = a*x + b", x=-0.6, ha="left")
    ax2.grid(axis="y", visible=False)
    ax2.spines["left"].set_visible(False)

    _finish(
        fig, "12-launch-costs.svg",
        "Measured on the reference card under Windows. Top: the cost of one call. Launching is cheap "
        "only while nothing waits; anything that needs a result on the host pays a full round trip. "
        "Bottom: on a tiny array, ten launches cost ten launch overheads, a CUDA graph removes most of "
        "that, and fusion leaves a single launch. On a large array launches no longer matter and a graph "
        "gains nothing, but the fused kernel still wins about tenfold, because it reads and writes the "
        "array once instead of ten times.",
    )


FIGURES = [fig_transfer_sweep, fig_stream_pipeline, fig_launch_costs]
