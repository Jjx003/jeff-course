"""Module 1 figures: where the transistors go, and the two hierarchies."""

from __future__ import annotations

from gpu_fundamentals_figures import INK, VIOLET, Diagram


def fig_cpu_vs_gpu() -> None:
    """A few latency-optimized cores against many throughput-optimized SMs."""
    d = Diagram(60)

    d.note(24, 59, "CPU: a few big cores", ha="center", va="top", scale=0.95, color=INK)
    d.note(76, 59, "GPU: 40 SMs of 64 lanes each", ha="center", va="top", scale=0.95,
           color=VIOLET)

    cores = []
    for cx in (13, 35):
        for cy in (41, 24):
            cores.append(d.box(cx, cy, "core", sub="big caches,\nprediction", w=19, h=14))
    llc = d.box(24, 7, "large shared cache", w=41, h=8, kind="inert")
    d.group(cores + [llc])

    sms = []
    cols, rows = 8, 5
    w, h, gx, gy = 4.4, 4.4, 1.2, 1.4
    x0 = 76 - (cols * w + (cols - 1) * gx) / 2 + w / 2
    for r in range(rows):
        for c in range(cols):
            sms.append(d.box(x0 + c * (w + gx), 47 - r * (h + gy), "", w=w, h=h, kind="key"))
    l2 = d.box(76, 7, "small L2", sub="4 MB", w=26, h=9, kind="inert")
    d.group(sms + [l2])
    d.note(76, 16.2, "2,560 arithmetic lanes", ha="center", scale=0.9, color=VIOLET)

    d.finish(
        "01-cpu-vs-gpu.svg",
        "Schematic, not to scale. A CPU spends its area making one thread fast: big caches, branch "
        "prediction, out-of-order windows. A GPU spends it on arithmetic lanes (64 per SM, 2,560 on the "
        "reference RTX 2070 SUPER) with small caches, and hides memory latency by keeping tens of "
        "thousands of threads resident.",
    )


def fig_hierarchy() -> None:
    """The compute hierarchy beside the memory hierarchy, with the card's numbers."""
    d = Diagram(80)

    d.note(24, 80, "COMPUTE", ha="center", va="top", scale=0.84, color=INK)
    d.note(76, 80, "MEMORY  (fastest and smallest at the top)", ha="center", va="top",
           scale=0.84, color=INK)

    d.column(24, 74, [
        ("GPU", "40 SMs", "op"),
        ("SM", "4 processing blocks, ≤ 1,024 threads", "key"),
        ("processing block", "1 warp scheduler, 16 FP32 lanes", "op"),
        ("warp", "32 threads, 1 instruction at a time", "op"),
        ("thread", "its own registers", "op"),
    ], w=45, h=10.4, gap=5.0, labels=["contains", "contains", "issues for", "contains"])

    mem = d.column(76, 74, [
        ("registers", "256 KB per SM, private to a thread", "key"),
        ("shared memory / L1", "96 KB per SM, ~25 ns, shared in a block", "op"),
        ("L2 cache", "4 MB, ~150 ns, shared by all SMs", "op"),
        ("DRAM (global memory)", "8 GB, ~300 ns, 448 GB/s", "op"),
    ], w=45, h=10.4, gap=5.0, arrows=False)

    host = d.box(76, 5.2, "host memory (CPU RAM)", sub="the other side of PCIe", w=45, h=10.4,
                 kind="inert")
    d.arrow(mem[-1], host, label="PCIe, ~12 GB/s", dashed=True)

    d.finish(
        "01-hierarchy.svg",
        "The two hierarchies of the reference RTX 2070 SUPER. Left: 40 SMs, each with four processing "
        "blocks, each with a warp scheduler that issues one instruction for a warp of 32 threads. Right: "
        "memory from fastest and smallest to slowest and largest, with the measured latency of a "
        "dependent load at each level. Host memory is reachable only by copies across PCIe.",
    )


FIGURES = [fig_cpu_vs_gpu, fig_hierarchy]
