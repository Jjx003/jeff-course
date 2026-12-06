"""Module 3 figures: divergence, latency hiding, and occupancy against ILP."""

from __future__ import annotations

import matplotlib.pyplot as plt

from gpu_fundamentals_figures import (
    AMBER,
    FIG_W,
    INK,
    MODEL,
    MUTED,
    REF,
    SOFTGREY,
    TEAL,
    VIOLET,
    Diagram,
    _finish,
    load_data,
)

T0, T1 = 22.0, 96.0


def fig_divergence() -> None:
    """One warp whose lanes disagree runs both paths; warps that agree do not."""
    d = Diagram(72)

    def t(frac: float) -> float:
        return T0 + frac * (T1 - T0)

    d.note(0, 72, "Lanes disagree:  if (threadIdx.x % 2 == 0) A(); else B();",
           va="top", color=INK, scale=0.9)
    rows = [(62, "lane 0"), (55.5, "lane 1"), (49, "lane 2"), (42.5, "lane 3")]
    for k, (y, name) in enumerate(rows):
        d.lane(y, name, x=T0 - 2)
        if k % 2 == 0:
            d.span(t(0.0), t(0.5), y, h=5, kind="key", label="path A")
            d.span(t(0.5), t(1.0), y, h=5, kind="ghost", label="masked off")
        else:
            d.span(t(0.0), t(0.5), y, h=5, kind="ghost", label="masked off")
            d.span(t(0.5), t(1.0), y, h=5, kind="alt", label="path B")
    d.note(t(0.5), 37.2, "lanes 4 to 31 alternate the same way", ha="center",
           italic=True, scale=0.82)
    d.brace(t(0.0), t(1.0), 33.6, "the warp pays time(A) + time(B)", color=AMBER, scale=0.9)

    d.note(0, 23.5, "Warps agree:  if ((threadIdx.x / 32) % 2 == 0) A(); else B();",
           va="top", color=INK, scale=0.9)
    d.lane(14, "warp 0, all lanes", x=T0 - 2)
    d.span(t(0.0), t(0.5), 14, h=5, kind="key", label="path A")
    d.lane(7.5, "warp 1, all lanes", x=T0 - 2)
    d.span(t(0.0), t(0.5), 7.5, h=5, kind="alt", label="path B")
    d.note(t(0.54), 10.75, "each warp runs one path,\nat full width", va="center",
           italic=True, scale=0.82)
    d.brace(t(0.0), t(0.5), 2.6, "time(A) or time(B), never both", color=TEAL, scale=0.9)

    d.finish(
        "03-divergence.svg",
        "Top: a branch on lane parity splits every warp. The warp issues path A with the odd lanes "
        "masked off, then path B with the even lanes masked off, so it pays for both. Bottom: a branch "
        "on warp parity costs nothing extra, because all 32 lanes of a warp agree. Measured on the "
        "reference card: 0.55 ms against 0.28 ms for the same arithmetic, a ratio of 1.99.",
    )


def fig_latency_hiding() -> None:
    """Four warps on one scheduler: while three wait on memory, one issues."""
    d = Diagram(60)

    L, M = 18.0, 6.0         # schematic: latency 18 cycles, 6 instructions per round
    SPAN = 48.0

    def t(c: float) -> float:
        return T0 + (c / SPAN) * (T1 - T0)

    ys = [56, 49, 42, 35]
    for w, y in enumerate(ys):
        d.lane(y, f"warp {w}", x=T0 - 2)
        start = w * M
        c = 0.0
        # Before its first turn, a warp is simply waiting for the scheduler.
        if start > 0:
            d.span(t(0), t(start), y, h=5, kind="inert")
        c = start
        while c < SPAN:
            e = min(c + M, SPAN)
            d.span(t(c), t(e), y, h=5, kind="key", label="issue" if e - c >= M else None)
            c = e
            if c >= SPAN:
                break
            e = min(c + L, SPAN)
            d.span(t(c), t(e), y, h=5, kind="warn",
                   label="waiting on its load" if e - c >= L else None)
            c = e

    # The scheduler row is drawn solid: the point of the figure is that it
    # never has an empty slot.
    d.lane(24, "scheduler", x=T0 - 2)
    for s in range(int(SPAN // M)):
        d.span(t(s * M), t((s + 1) * M), 24, h=5.4, kind="solid", label=f"w{s % 4}")

    d.scale(T0, T1, 17.5, [(t(c), f"{c:.0f}") for c in (0, 12, 24, 36, 48)],
            label="time (cycles, schematic)")

    d.span(T0, T0 + 3, 1.5, h=3.0, kind="key")
    d.note(T0 + 4.5, 1.5, "issuing", scale=0.84)
    d.span(41, 44, 1.5, h=3.0, kind="warn")
    d.note(45.5, 1.5, "stalled: load in flight", scale=0.84)
    d.span(76, 79, 1.5, h=3.0, kind="inert")
    d.note(80.5, 1.5, "not started yet", scale=0.84)

    d.finish(
        "03-latency-hiding.svg",
        "One warp scheduler and four resident warps. Each warp issues a few instructions ending in a "
        "load, then waits for the data. Every warp's registers stay in the register file, so the "
        "scheduler switches to another ready warp at no cost. Here a load takes 18 cycles and each "
        "warp issues 6 between loads, so 1 + 18/6 = 4 warps keep the scheduler busy on every cycle.",
    )


def fig_occupancy_vs_ilp() -> None:
    """Measured copy bandwidth against resident warps, for 1, 2 and 4 loads per thread."""
    data = load_data("03_ilp.json")
    ceiling = max(data["plain_copy_gbps"])
    sms = 40
    colours = {"1": SOFTGREY, "2": TEAL, "4": VIOLET}
    names = {"1": "1 load", "2": "2 loads", "4": "4 loads"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.5))
    for key, pts in data["series"].items():
        warps = [p["warps_per_sm"] for p in pts]
        best = [max(p["gbps"]) for p in pts]
        kb = [w * 32 * 4 * int(key) / 1024 for w in warps]
        ax1.plot(warps, best, "o-", color=colours[key], linewidth=2.2, markersize=6,
                 zorder=3 + int(key))
        ax2.plot(kb, best, "o", color=colours[key], markersize=7, zorder=3 + int(key))
        ax1.text(3.6, best[0], names[key], ha="right", va="center", fontsize=10.5,
                 color=colours[key] if key != "1" else MUTED, fontweight="semibold")

    for ax in (ax1, ax2):
        ax.axhline(ceiling, color=REF, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.set_ylim(0, 460)
        ax.set_yticks([0, 100, 200, 300, 400])
        ax.grid(axis="x", visible=False)
    ax1.set_ylabel("copy bandwidth (GB/s)")
    ax2.tick_params(labelleft=False)
    ax2.text(0.27, ceiling + 12, f"full-occupancy copy, {ceiling:.0f} GB/s", color=REF,
             fontsize=10, ha="left", va="bottom")
    ax1.scatter([8], [386], s=190, facecolor="none", edgecolor=VIOLET, linewidth=1.3, zorder=9)
    ax1.text(8, 412, "copy speed at 25%", color=VIOLET, fontsize=10, ha="center",
             va="bottom", fontweight="semibold")

    ax1.set_xscale("log", base=2)
    ax1.set_xlim(2.3, 40)
    ax1.set_xticks([4, 8, 16, 32])
    ax1.set_xticklabels(["4\n12.5%", "8\n25%", "16\n50%", "32\n100%"])
    ax1.minorticks_off()
    ax1.set_xlabel("resident warps per SM (occupancy)")
    ax1.set_title("Against occupancy")

    # Little's law: bandwidth = bytes in flight / latency, summed over 40 SMs.
    latency_ns = 240.0
    xs = [0.25 * 2 ** (k / 8) for k in range(0, 8 * 6 + 1)]
    ys = [min(ceiling, sms * x * 1024 / latency_ns) for x in xs]
    ax2.plot(xs, ys, color=MODEL, linewidth=1.4, zorder=2)
    ax2.text(0.64, 245, "Little's law,\n240 ns latency", color=MODEL, fontsize=10,
             ha="right", va="center")
    ax2.set_xscale("log", base=2)
    ax2.set_xlim(0.25, 22)
    ax2.set_xticks([0.5, 1, 2, 4, 8, 16])
    ax2.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
    ax2.minorticks_off()
    ax2.set_xlabel("load bytes in flight per SM (KB)")
    ax2.set_title("Against bytes in flight")

    _finish(
        fig,
        "03-occupancy-vs-ilp.svg",
        "A 256 MB copy on the reference RTX 2070 SUPER, with resident warps per SM capped by reserving "
        "unused shared memory, and each thread issuing 1, 2 or 4 independent loads before its first "
        "store (best of five runs). Left: at 25% occupancy, four loads per thread match the "
        "full-occupancy copy. Right: against bytes in flight the three series fall on one curve, "
        "Little's law with a latency near 240 ns.",
    )


FIGURES = [fig_divergence, fig_latency_hiding, fig_occupancy_vs_ilp]
