"""Figures for module 08, parallel reduction."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from gpu_fundamentals_figures import (
    AMBER, FIG_W, INK, MUTED, REF, REF_BAR, TEAL, VIOLET, Diagram, _finish, label_bars,
    load_data,
)


def fig_reduction_tree() -> None:
    """Sequential-addressing tree over 8 slots: three halving steps."""
    d = Diagram(62)
    vals = [3, 1, 7, 0, 4, 1, 6, 3]
    w, gap, left = 7.6, 2.3, 20.0
    xs = [left + w / 2 + k * (w + gap) for k in range(8)]
    ys = [56, 38.5, 21, 3.5]
    names = ["load\nall 8 threads", "s = 4\nthreads 0-3", "s = 2\nthreads 0-1",
             "s = 1\nthread 0"]

    rows = []
    cur = vals[:]
    live = 8
    for level, y in enumerate(ys):
        if level > 0:
            s = live // 2
            cur = [cur[k] + cur[k + s] if k < s else cur[k] for k in range(8)]
            live = s
        row = []
        for k in range(8):
            if level == 0:
                kind = "op"
            elif k < live:
                kind = "solid" if live == 1 else "alt"
            else:
                kind = "ghost"
            row.append(d.box(xs[k], y, str(cur[k]), w=w, h=7.6, kind=kind))
        rows.append(row)
        d.lane(y, names[level], x=17)

    live = 8
    for level in range(1, 4):
        s = live // 2
        for k in range(s):
            d.arrow(rows[level - 1][k], rows[level][k])
            d.arrow(rows[level - 1][k + s].bottom, rows[level][k].top, color=TEAL, width=1.3)
        live = s

    d.finish(
        "08-reduction-tree.svg",
        "A block of 8 threads sums its values in shared memory with sequential addressing. At step s "
        "the first s threads each add the slot s places above them (teal arrows) into their own slot; "
        "a __syncthreads() separates the steps. Live slots are always a contiguous prefix, so whole "
        "warps drop out together. 8 values take log2(8) = 3 steps and 4 + 2 + 1 = 7 additions; dashed "
        "slots are no longer read.",
    )


def fig_reduction_variants() -> None:
    """Measured GB/s of every reduction variant on the reference card."""
    data = load_data("08_reduction.json")
    v = data["variants"]
    ATOM, TREE, GRID, REFC = AMBER, TEAL, VIOLET, REF_BAR
    order = [
        ("atomic per element (float)", "atomicAdd per element, float", ATOM),
        ("atomic, no warp merging", "atomicAdd, int, unmerged", ATOM),
        ("tree, interleaved divergent", "tree, interleaved (tid % 2s)", TREE),
        ("tree, interleaved strided", "tree, interleaved (2s · tid)", TREE),
        ("tree, sequential", "tree, sequential addressing", TREE),
        ("atomic per element (int)", "atomicAdd, int, compiler-merged", ATOM),
        ("tree + warp shuffle", "tree + warp-shuffle finish", TREE),
        ("grid-stride + shuffle", "grid-stride, then tree + shuffle", GRID),
        ("cp.sum", "cp.sum (CuPy)", REFC),
        ("read-only pass", "read-only pass (ceiling)", REFC),
    ]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    vals = [sorted(v[key])[1] for key, _, _ in order]  # median of three runs
    ys = list(range(len(order)))
    ax.barh(ys, vals, color=[c for _, _, c in order], height=0.66)
    label_bars(ax, ys, vals, lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}", pad=5,
               bold={7})
    ax.set_yticks(ys)
    ax.set_yticklabels([o[1] for o in order])
    ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[7].set_color(VIOLET)
    ax.get_yticklabels()[7].set_fontweight("semibold")
    ax.axvline(448, color=REF, linestyle=(0, (4, 3)), linewidth=1.1)
    ax.text(446, -0.55, "448 DRAM spec", ha="right", va="bottom", fontsize=10, color=REF)
    ax.set_xlim(0, 470)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("GB/s read (sum of 67M int32, 256 MB)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)

    # Family key in the empty lower right, instead of a boxed legend.
    kx, ky = 232, 4.3
    for i, (col, text) in enumerate(((ATOM, "one atomic per element"),
                                     (TREE, "tree, one element per thread"),
                                     (GRID, "grid-stride, many per thread"),
                                     (REFC, "references"))):
        y = ky - i * 0.95
        ax.add_patch(mpatches.Rectangle((kx, y - 0.28), 12, 0.56, color=col, clip_on=False))
        ax.text(kx + 17, y, text, va="center", ha="left", fontsize=10, color=MUTED)
    _finish(
        fig, "08-reduction-variants.svg",
        "Measured on the reference RTX 2070 SUPER (median of three runs). One atomic per element is fast "
        "only for int, where the compiler merges a warp's 32 atomics into one; unmerged it manages 7 GB/s. "
        "Trees that give each thread one element pay a whole tree per 256 elements; summing many "
        "elements per thread first (grid-stride) is what reaches the read-only ceiling.",
    )


FIGURES = [fig_reduction_tree, fig_reduction_variants]
