#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the figures for the Database Implementation in C++ course.

Run with:

    uv run tools/course-figures/database_implementation_figures.py

Figures are written as SVG into `static/courses/database-implementation/`.

Every number in a figure is taken from the module text or recomputed here:
the RAII, buffer-pool, B+ tree and extendible-hash pictures replay the exact
demo each lab's main() runs; the slotted-page and tuple byte maps are the
lab's own inserts laid out byte by byte; the join-cost and selectivity plots
are the closed forms the theory pages state (the skewed column is a Zipf
distribution evaluated exactly, not sampled).

The look (palette, caption band, diagramkit wiring) is shared with
`tensors_figures.py` and `gpu_fundamentals_figures.py`. Diagrams are checked
mechanically as they are written; any overflow, overlap or caption problem
prints a line starting with "!". Set FIG_PREVIEW_DIR to also write PNGs.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "static" / "courses" / "database-implementation"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFTGREY = "#94a3b8"
PALEGREY = "#cbd5e1"
WASH = "#f1f5f9"
SLATE = "#64748b"
VIOLET = "#4a2b7a"
VIOLET_MID = "#8b74b8"
VIOLET_FILL = "#f2eff8"
TEAL = "#0f766e"
TEAL_FILL = "#ecf5f4"
AMBER = "#b45309"
AMBER_FILL = "#fdf4e7"

FIG_W = 7.2
CAPTION_PT = 10.0
CAPTION_LEAD = 1.42
CAPTION_PAD = 0.12
FONT = ["Segoe UI", "DejaVu Sans"]

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.edgecolor": SOFTGREY,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2.0,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)

_MEASURE = RendererAgg(10, 10, 72)


def _text_width_in(s: str, size: float) -> float:
    w, _, _ = _MEASURE.get_text_width_height_descent(
        s, FontProperties(family=FONT, size=size), ismath=False)
    return w / 72.0


def wrap_caption(caption: str, width_in: float) -> str:
    """Re-flow a caption to the figure width, measuring the real font."""
    words = [w for w in " ".join(caption.split("\n")).split(" ") if w]
    room = width_in - 2 * CAPTION_PAD - 0.05
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if cur and _text_width_in(trial, CAPTION_PT) > room:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    return "\n".join(lines)


def caption_band_in(lines: int) -> float:
    return 2 * CAPTION_PAD + 0.06 + lines * CAPTION_PT * CAPTION_LEAD / 72.0


def canvas(xlim, ylim, *, width_in: float = FIG_W, pad_in=(0.0, 0.0, 0.0, 0.0)):
    """A hand-drawn figure in data units with equal aspect, sized so the axes
    fill it exactly. `pad_in` is blank space (left, right, bottom, top)."""
    xr, yr = xlim[1] - xlim[0], ylim[1] - ylim[0]
    left, right, bottom, top = pad_in
    draw_w = width_in - left - right
    draw_h = draw_w * yr / xr
    h = draw_h + bottom + top
    fig = plt.figure(figsize=(width_in, h))
    ax = fig.add_axes((left / width_in, bottom / h, draw_w / width_in, draw_h / h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax._canvas = True
    return fig, ax


def _finish(fig, name: str, caption: str) -> None:
    """Add the caption band under the drawing, draw the caption, write the SVG."""
    w, h = fig.get_size_inches()
    band = getattr(fig, "_band_in", None)
    if band is None:
        caption = wrap_caption(caption, w)
        band = caption_band_in(caption.count("\n") + 1)
        total = h + band
        fig.set_size_inches(w, total)
        if any(getattr(ax, "_canvas", False) for ax in fig.axes):
            for ax in fig.axes:
                p = ax.get_position(original=True)
                ax.set_position((p.x0, (p.y0 * h + band) / total, p.width, p.height * h / total))
        else:
            fig.tight_layout(rect=(0.0, band / total, 1.0, 1.0), pad=0.6)
        h = total
    if caption:
        fig.text(CAPTION_PAD / w, CAPTION_PAD / h, caption, fontsize=CAPTION_PT, color=MUTED,
                 va="bottom", ha="left", linespacing=CAPTION_LEAD)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote static/courses/database-implementation/{name}")


sys.path.insert(0, str(HERE))
import diagramkit  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


class Diagram(diagramkit.Diagram):
    """diagramkit's canvas with a caption band wrapped to the figure width."""

    def __init__(self, height: float, *, width_in: float = FIG_W) -> None:
        super().__init__(height, width_in=width_in, caption_lines=1)
        m = diagramkit.MARGIN
        self._drawn_in = width_in * (height + 2 * m) / (100.0 + 2 * m)
        self._width_in = width_in

    def finish(self, name: str, caption: str) -> None:
        draw = diagramkit.DRAW_CAPTIONS
        caption = wrap_caption(caption, self._width_in) if draw else caption
        lines = caption.count("\n") + 1
        band = caption_band_in(lines) if draw else 0.0
        total = self._drawn_in + band
        self.fig.set_size_inches(self._width_in, total)
        self.ax.set_position((0, band / total, 1, self._drawn_in / total))
        self.fig._band_in = band
        self.caption_lines = lines
        super().finish(name, caption if draw else "")


# ---------------------------------------------------------------------------
# Small drawing helpers for hand-placed arrays
# ---------------------------------------------------------------------------

def cell(ax, x, y, text, *, w=1.0, h=1.0, face=WASH, edge=SOFTGREY, color=INK,
         size=10.5, weight="normal", lw=0.9, ls="-", z=2):
    """One array cell with its lower-left corner at (x, y)."""
    ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                                    linewidth=lw, linestyle=ls, zorder=z))
    if text != "":
        ax.text(x + w / 2, y + h / 2, str(text), ha="center", va="center", fontsize=size,
                color=color, fontweight=weight, zorder=z + 1)


def grid(ax, x, y, rows, *, w=1.0, h=1.0, faces=None, size=10.5, colors=None, edge=SOFTGREY,
         ls="-"):
    """A matrix of cells; `rows` is a list of lists of labels. (x, y) is the
    top-left corner, rows go downward."""
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            face = faces[r][c] if faces else WASH
            color = colors[r][c] if colors else INK
            cell(ax, x + c * w, y - (r + 1) * h, v, w=w, h=h, face=face, size=size,
                 color=color, edge=edge, ls=ls)


def arc(ax, a, b, *, rad=-0.45, color=VIOLET, lw=1.4, z=4):
    ax.add_patch(mpatches.FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                          connectionstyle=f"arc3,rad={rad}", color=color,
                                          linewidth=lw, zorder=z, shrinkA=1, shrinkB=1))


def label(ax, x, y, s, *, size=10.5, color=INK, ha="center", va="center", weight="normal",
          style="normal"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight=weight,
            style=style)


# ---------------------------------------------------------------------------
# Module 1: RAII lifetimes
# ---------------------------------------------------------------------------

def fig_raii_lifetimes() -> None:
    """The module 1 demo's objects as lifetimes, in the order main() runs."""
    d = Diagram(60)

    def X(t):
        return 30 + 8.2 * t

    d.lane(50, "fh  (FileHandle)", x=27)
    d.lane(40, "f1  (Frame)", x=27)
    d.lane(31, "f2 = f1  (copy)", x=27)
    d.lane(21, "guard  (PageGuard)", x=27)
    d.span(X(0), X(8.4), 50, h=5.5, kind="key", label="fd open: close() runs in ~FileHandle")
    d.span(X(1), X(5), 40, h=5.5, kind="op", label="use_count 1, 2, 1")
    d.span(X(2), X(3), 31, h=5.5, kind="alt", label="2")
    d.span(X(6), X(7), 21, h=5.5, kind="op", label="pin")
    d.note(X(5) + 1.2, 44.6, "count hits 0: deleter prints", scale=0.74)
    d.note(X(5) + 1.2, 41.0, "\"Frame destroyed\"", scale=0.74)
    d.note(X(6) - 1.2, 23.4, "at }, deleter unpins, prints", scale=0.74, ha="right")
    d.note(X(6) - 1.2, 19.8, "\"PageGuard released\"", scale=0.74, ha="right")
    d.scale(X(0), X(8.4), 11, [
        (X(0), "open"), (X(1), "f1"), (X(2), "f2"), (X(3), "}"), (X(5), "}"),
        (X(6), "guard"), (X(7), "}"), (X(8.4), "return"),
    ], label="main() from top to bottom; } marks the end of a block scope")
    d.finish("01-raii-lifetimes.svg",
             "The lab's main() as lifetimes. Every release happens at a closing brace, with no "
             "explicit close, unpin or delete call: the copy f2 only bumps the shared count, "
             "the Frame's deleter fires when the last copy goes out of scope, the PageGuard "
             "unpins when its block ends, and the FileHandle, declared first, is destroyed last.")


# ---------------------------------------------------------------------------
# Module 2: a move steals the pointer
# ---------------------------------------------------------------------------

def _obj(ax, x, y, name, fields, *, face=WASH, edge=SOFTGREY, w=6.2, fh=1.0):
    """An object box with one row per field; returns the y-centre of each row."""
    label(ax, x + w / 2, y + 0.55, name, weight="semibold", size=10.5)
    centres = []
    for k, (fname, val, col) in enumerate(fields):
        yy = y - (k + 1) * fh
        ax.add_patch(mpatches.Rectangle((x, yy), w, fh, facecolor=face, edgecolor=edge, lw=0.9))
        label(ax, x + 0.25, yy + fh / 2, fname, ha="left", size=10, color=MUTED)
        label(ax, x + w - 0.25, yy + fh / 2, val, ha="right", size=10, color=col,
              weight="semibold")
        centres.append(yy + fh / 2)
    return centres


def _heap(ax, x, y, vals=("", "", "", ""), *, s=1.0):
    for k, v in enumerate(vals):
        cell(ax, x + k * s, y, v, w=s, h=s, face=VIOLET_FILL, edge=VIOLET_MID, size=10)
    label(ax, x + len(vals) * s / 2, y - 0.45, "heap: 4 ints", size=9.5, color=MUTED)


def fig_move_steal() -> None:
    fig, ax = canvas((0, 26), (-1.0, 7.4), pad_in=(0.1, 0.1, 0.0, 0.05))
    label(ax, 6.5, 7.0, "before:  Buffer<int> dst(std::move(src));", weight="semibold", size=10.5)
    rows = _obj(ax, 0.6, 5.6, "src", [("data_", "0x...", VIOLET), ("size_", "4", INK),
                                      ("cap_", "4", INK)])
    _heap(ax, 8.2, 3.3)
    ax.annotate("", xy=(8.2, 3.8), xytext=(6.8, rows[0]),
                arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.4))
    ax.plot([13.0, 13.0], [-0.6, 7.2], color=PALEGREY, lw=1.0)
    label(ax, 19.6, 7.0, "after", weight="semibold", size=10.5)
    rows_s = _obj(ax, 13.8, 5.6, "src (moved-from)", [("data_", "nullptr", AMBER),
                                                      ("size_", "0", AMBER), ("cap_", "0", AMBER)],
                  face=AMBER_FILL, edge=AMBER)
    rows_d = _obj(ax, 13.8, 1.6, "dst", [("data_", "0x...", VIOLET), ("size_", "4", INK),
                                         ("cap_", "4", INK)], fh=0.8)
    _heap(ax, 21.6, 3.3)
    ax.annotate("", xy=(21.6, 3.8), xytext=(20.0, rows_d[0]),
                arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.4))
    label(ax, 2.0 + 1.6, 0.9, "no allocation, no copy of the 4 ints:", size=9.5, color=MUTED)
    label(ax, 2.0 + 1.6, 0.25, "3 words copied, 3 words zeroed", size=9.5, color=MUTED)
    _finish(fig, "02-move-steal.svg",
            "A move constructor transfers ownership instead of duplicating it. dst copies the "
            "pointer, size and capacity out of src, then src is reset to nullptr and 0 (amber). "
            "The heap block never moves and is never copied, and because src no longer points at "
            "it, src's destructor has nothing to free: exactly one owner, exactly one delete[].")


# ---------------------------------------------------------------------------
# Module 3: the free list inside the slots
# ---------------------------------------------------------------------------

def fig_free_list() -> None:
    fig, ax = canvas((-2.6, 24.2), (-1.6, 6.6), pad_in=(0.1, 0.1, 0.0, 0.05))
    s = 2.6
    used = {0: "obj 0", 3: "obj 30"}
    # Free list after deallocate(slot 1) then deallocate(slot 2): head -> 2 -> 1 -> 4 -> ... -> 7.
    order = [2, 1, 4, 5, 6, 7]
    for k in range(8):
        if k in used:
            cell(ax, k * s, 2.0, used[k], w=s, h=1.4, face=VIOLET_FILL, edge=VIOLET_MID, size=9.5)
        else:
            nxt = order[order.index(k) + 1] if order.index(k) + 1 < len(order) else None
            cell(ax, k * s, 2.0, f"next={nxt}" if nxt is not None else "next=null", w=s, h=1.4,
                 face=TEAL_FILL, edge=TEAL, size=9, color=TEAL)
        label(ax, k * s + s / 2, 1.55, f"slot {k}", size=9, color=MUTED)
    # Arcs for the chain, above the strip.
    for a, b in zip(order, order[1:]):
        rad = -0.5 if b > a else 0.5
        y = 3.4
        arc(ax, (a * s + s / 2, y), (b * s + s / 2, y), rad=rad if b > a else -0.5, color=TEAL,
            lw=1.2)
    label(ax, -2.5, 5.5, "free_list_", ha="left", size=10.5, color=TEAL, weight="semibold")
    ax.annotate("", xy=(2 * s + s / 2, 3.45), xytext=(0.2, 5.5),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3,
                                connectionstyle="arc3,rad=-0.25"))
    label(ax, 10.4, -0.2, "allocate() pops the head: slot 2 first, then slot 1.   "
          "deallocate(p) pushes p on the head.", size=9.8, color=INK)
    label(ax, 10.4, -1.1, "The next pointers live inside the free slots themselves: "
          "no memory is spent on bookkeeping.", size=9.8, color=MUTED)
    _finish(fig, "03-free-list.svg",
            "The lab's SlabAllocator after allocating slots 0 to 3 and then freeing slot 1 and "
            "slot 2, in that order. Each free slot stores a pointer to the next free slot, so the "
            "free list is a stack threaded through the pool. The last slot freed (2) is the first "
            "handed out again, which is why the lab's re-allocations print addr2 and then addr1.")


# ---------------------------------------------------------------------------
# Module 4: the slotted page
# ---------------------------------------------------------------------------

def fig_slotted_page() -> None:
    fig, ax = canvas((0, 30), (-3.6, 7.6), pad_in=(0.1, 0.1, 0.0, 0.05))
    y, h = 2.4, 1.8
    # Segments: (x0, x1, label, face, edge, ink, byte range text)
    segs = [
        (0.0, 3.0, "hdr", WASH, SOFTGREY, INK, "0-3"),
        (3.0, 6.0, "slot 0", VIOLET_FILL, VIOLET_MID, INK, "4-7"),
        (6.0, 9.0, "slot 1", AMBER_FILL, AMBER, AMBER, "8-11"),
        (9.0, 12.0, "slot 2", VIOLET_FILL, VIOLET_MID, INK, "12-15"),
        (12.0, 20.6, "free space: 4067 bytes", "#ffffff", SOFTGREY, MUTED, "16-4082"),
        (20.6, 22.4, "DB", TEAL_FILL, TEAL, INK, "4083"),
        (22.4, 26.0, "World!", WASH, SOFTGREY, SOFTGREY, "4085"),
        (26.0, 29.6, "Hello", TEAL_FILL, TEAL, INK, "4091"),
    ]
    for x0, x1, text, face, edge, ink, rng in segs:
        ax.add_patch(mpatches.Rectangle((x0, y), x1 - x0, h, facecolor=face, edgecolor=edge,
                                        lw=1.0, ls=(0, (3, 2)) if text.startswith("free") else "-"))
        label(ax, (x0 + x1) / 2, y + h / 2, text, size=9.8, color=ink)
        label(ax, x0 + 0.05, y - 0.35, rng, size=8.4, color=MUTED, ha="left", va="top")
    label(ax, 29.6, y - 0.35, "4096", size=8.4, color=MUTED, ha="right", va="top")
    # Slot pointers.
    targets = {3.0: (26.0, VIOLET_MID, "(4091, 5)"), 6.0: (22.4, AMBER, "(4085, 0)"),
               9.0: (20.6, VIOLET_MID, "(4083, 2)")}
    for (sx, (tx, col, text)), rad in zip(targets.items(), (-0.32, -0.3, -0.35)):
        ax.annotate("", xy=(tx + 0.4, y + h + 0.05), xytext=(sx + 1.5, y + h + 0.05),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2,
                                    ls=(0, (4, 2.5)) if col == AMBER else "-",
                                    connectionstyle=f"arc3,rad={rad}"))
        label(ax, sx + 1.5, y + h + 0.45, text, size=8.8, color=col, va="bottom")
    # Growth arrows.
    ax.annotate("", xy=(15.2, y - 1.5), xytext=(12.2, y - 1.5),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0))
    label(ax, 15.2, y - 2.1, "slot array grows up", size=9, color=SLATE, ha="right")
    ax.annotate("", xy=(17.4, y - 1.5), xytext=(20.4, y - 1.5),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0))
    label(ax, 17.4, y - 2.1, "tuples grow down", size=9, color=SLATE, ha="left")
    label(ax, 0.0, y - 2.9, "byte offsets; the free region is drawn shorter than its real size",
          size=8.8, color=SOFTGREY, ha="left", style="italic")
    _finish(fig, "04-slotted-page.svg",
            "The lab's 4096-byte page after inserting Hello, World! and DB and deleting slot 1. "
            "Each 4-byte slot holds (offset, length) of its tuple. Deleting slot 1 only sets its "
            "length to 0 (amber, a tombstone): the World! bytes stay where they were, and the "
            "free space is still 4096 - 13 - 16 = 4067 bytes, the same before and after the delete.")


# ---------------------------------------------------------------------------
# Module 6: buffer pool trace
# ---------------------------------------------------------------------------

def fig_buffer_pool_trace() -> None:
    steps = [
        ("NewPage -> page 0", ("p0", 1, False), (None, 0, False), [], ""),
        ("NewPage -> page 1", ("p0", 1, False), ("p1", 1, False), [], ""),
        ("FetchPage 0 (hit)", ("p0", 2, False), ("p1", 1, False), [], ""),
        ("UnpinPage 0", ("p0", 1, False), ("p1", 1, False), [], ""),
        ("UnpinPage 0", ("p0", 0, False), ("p1", 1, False), ["F0"], ""),
        ("UnpinPage 1", ("p0", 0, False), ("p1", 0, False), ["F1", "F0"], ""),
        ("FetchPage 2 (miss)", ("p2", 1, True), ("p1", 0, False), ["F1"], "evict back: F0 (page 0)"),
        ("FetchPage 1 (hit)", ("p2", 1, False), ("p1", 1, False), [], ""),
        ("FetchPage 3", ("p2", 1, False), ("p1", 1, False), [], "list empty: nullptr"),
        ("UnpinPage 2", ("p2", 0, False), ("p1", 1, False), ["F0"], ""),
    ]
    n = len(steps)
    rh = 1.0
    fig, ax = canvas((0, 30), (-0.4, n * rh + 1.6), pad_in=(0.1, 0.1, 0.0, 0.05))
    cols = {"op": 0.2, "f0": 9.4, "f1": 13.9, "lru": 18.6}
    top = n * rh + 0.8
    label(ax, cols["op"], top, "call", ha="left", weight="semibold", size=10)
    label(ax, cols["f0"] + 2.0, top, "frame 0", weight="semibold", size=10)
    label(ax, cols["f1"] + 2.0, top, "frame 1", weight="semibold", size=10)
    label(ax, cols["lru"], top, "LRU list  (front ... back = victim)", ha="left",
          weight="semibold", size=10)
    for i, (op, f0, f1, lru, note) in enumerate(steps):
        yy = (n - 1 - i) * rh
        if i % 2 == 0:
            ax.add_patch(mpatches.Rectangle((0, yy), 30, rh, facecolor="#eef2f7",
                                            edgecolor="none", zorder=0))
        label(ax, cols["op"], yy + rh / 2, op, ha="left", size=9.6)
        for key, (pg, pin, new) in (("f0", f0), ("f1", f1)):
            if pg is None:
                cell(ax, cols[key], yy + 0.12, "free", w=4.0, h=rh - 0.24, face="none",
                     edge=SOFTGREY, color=SOFTGREY, size=9, ls=(0, (3, 2)))
                continue
            face = VIOLET_FILL if pin > 0 else TEAL_FILL
            edge = VIOLET_MID if pin > 0 else TEAL
            cell(ax, cols[key], yy + 0.12, f"{pg}  pin {pin}", w=4.0, h=rh - 0.24, face=face,
                 edge=AMBER if new else edge, size=9, lw=1.6 if new else 0.9)
        x = cols["lru"]
        for j, f in enumerate(lru):
            cell(ax, x + j * 2.2, yy + 0.12, f, w=1.8, h=rh - 0.24, face=TEAL_FILL, edge=TEAL,
                 size=9)
        if not lru:
            label(ax, x, yy + rh / 2, "(empty)", ha="left", size=9, color=SOFTGREY)
        if note:
            label(ax, x + 4.8, yy + rh / 2, note, ha="left", size=9, color=AMBER)
    _finish(fig, "06-buffer-pool-trace.svg",
            "The lab's demo, one call per row, with a two-frame pool. Pinned frames (violet) are "
            "never on the LRU list; a frame joins its front when its pin count drops to 0 "
            "(teal). Page 0 became evictable before page 1, so it sits at the back and is the "
            "victim when page 2 needs a frame (amber outline). Once both frames are pinned again "
            "the list is empty and FetchPage 3 must return nullptr.")


# ---------------------------------------------------------------------------
# Module 7: B+ tree split cascade
# ---------------------------------------------------------------------------

def fig_bplus_split() -> None:
    d = Diagram(88)
    # Before inserting 10.
    d.note(2, 85, "before Insert(10)", scale=0.85, color=INK)
    r0 = d.box(50, 76, "3 | 5 | 7", sub="root, 3 keys, 4 children", w=26, h=11)
    xs = [14, 38, 62, 86]
    leaves0 = [("1 2", "op"), ("3 4", "op"), ("5 6", "op"), ("7 8 9", "key")]
    nodes0 = [d.box(x, 58, t, w=17, h=8, kind=k) for x, (t, k) in zip(xs, leaves0)]
    for nd in nodes0:
        d.arrow(r0, nd)
    for a, b in zip(nodes0, nodes0[1:]):
        d.arrow(a, b, color=SOFTGREY)
    # After.
    d.note(2, 44, "after Insert(10)", scale=0.85, color=INK)
    root = d.box(50, 36, "5", sub="new root", w=16, h=10, kind="alt")
    left = d.box(26, 22, "3", w=12, h=8)
    right = d.box(72, 22, "7 | 9", w=16, h=8, kind="alt")
    d.arrow(root, left)
    d.arrow(root, right)
    lx = [8, 26, 46, 66, 88]
    leaves1 = ["1 2", "3 4", "5 6", "7 8", "9 10"]
    lv = [d.box(x, 6, t, w=13, h=8, kind="alt" if t in ("7 8", "9 10") else "op")
          for x, t in zip(lx, leaves1)]
    d.arrow(left, lv[0])
    d.arrow(left, lv[1])
    for k in (2, 3, 4):
        d.arrow(right, lv[k])
    for a, b in zip(lv, lv[1:]):
        d.arrow(a, b, color=SOFTGREY)
    d.finish("07-bplus-split.svg",
             "The last insert of the lab (ORDER = 4) triggers both kinds of split. The leaf "
             "7 8 9 10 overflows and splits into 7 8 and 9 10, and 9 is copied up. The root "
             "then holds 3 5 7 9 and 5 children, one too many, so it splits too: 5 moves up into a "
             "new root and is not kept below, leaving internal nodes 3 and 7 9. Grey arrows are "
             "the leaf chain that range scans follow.")


# ---------------------------------------------------------------------------
# Module 8: extendible hashing
# ---------------------------------------------------------------------------

def fig_extendible_hash() -> None:
    d = Diagram(70)
    panels = [
        (0, "after keys 1 to 8 (g = 1)", ["0", "1"], {"0": 0, "1": 1},
         [("2 4 6 8", "l = 1, full", "warn"), ("1 3 5 7", "l = 1, full", "warn")]),
        (34, "insert 9: double, split (g = 2)", ["00", "01", "10", "11"],
         {"00": 0, "01": 1, "10": 0, "11": 2},
         [("2 4 6 8", "l = 1, full", "warn"), ("1 5 9", "l = 2", "alt"), ("3 7", "l = 2", "alt")]),
        (68, "insert 10: split only (g = 2)", ["00", "01", "10", "11"],
         {"00": 0, "01": 1, "10": 2, "11": 3},
         [("4 8", "l = 2", "alt"), ("1 5 9", "l = 2", "op"), ("2 6 10", "l = 2", "alt"),
          ("3 7", "l = 2", "op")]),
    ]
    for x0, title, dirs, ptr, buckets in panels:
        d.note(x0 + 1, 66, title, scale=0.78, color=INK)
        nb = len(buckets)
        dir_nodes = []
        for k, lab in enumerate(dirs):
            yy = 54 - k * 11
            dir_nodes.append(d.box(x0 + 5, yy, lab, w=7, h=8, kind="inert"))
        b_nodes = []
        for k, (keys, sub, kind) in enumerate(buckets):
            yy = 54 - k * (33 / max(nb - 1, 1)) if nb > 1 else 54
            if nb == 2:
                yy = 54 - k * 11
            b_nodes.append(d.box(x0 + 22, yy, keys, sub=sub, w=17, h=10, kind=kind))
        for lab, node in zip(dirs, dir_nodes):
            d.arrow(node, b_nodes[ptr[lab]], color=SLATE)
    d.note(50, 4, "directory index = low g bits of the key;  l = local depth of a bucket",
           ha="center", scale=0.78, italic=True)
    d.finish("08-extendible-hash.svg",
             "The lab's inserts 1 to 10 with 4 entries per bucket. Key 9 finds bucket 01 full with "
             "local depth equal to the global depth, so the directory doubles (each pointer copied "
             "twice) and the bucket splits on its second bit. Key 10 finds bucket 10 full, but that "
             "bucket's local depth is 1 < 2, so it splits without doubling. Result: global depth "
             "2 and 4 distinct buckets.")


# ---------------------------------------------------------------------------
# Module 9: tuple bytes
# ---------------------------------------------------------------------------

def fig_tuple_bytes() -> None:
    import struct
    raw = (struct.pack("<i", 42) + struct.pack("<d", 3.14) + struct.pack("<I", 0)
           + b"Alice\x00")
    assert len(raw) == 22
    fig, ax = canvas((-0.4, 22.4), (-3.4, 3.4), pad_in=(0.1, 0.1, 0.0, 0.05))
    groups = [(0, 4, "id: INT32 = 42", VIOLET_FILL, VIOLET_MID),
              (4, 12, "score: FLOAT64 = 3.14", TEAL_FILL, TEAL),
              (12, 16, "name: offset 0", AMBER_FILL, AMBER),
              (16, 22, "variable section", WASH, SOFTGREY)]
    for k, byte in enumerate(raw):
        g = next(gr for gr in groups if gr[0] <= k < gr[1])
        if k >= 16:
            txt = "\\0" if byte == 0 else chr(byte)
        else:
            txt = f"{byte:02x}"
        cell(ax, k, 0, txt, face=g[3], edge="#ffffff", size=9.2)
        label(ax, k + 0.5, -0.4, str(k), size=8, color=MUTED)
    for x0, x1, text, face, edge in groups:
        ax.plot([x0 + 0.08, x0 + 0.08, x1 - 0.08, x1 - 0.08], [1.35, 1.6, 1.6, 1.35],
                color=edge, lw=1.0)
        label(ax, (x0 + x1) / 2, 2.05, text, size=9.5, color=INK)
    ax.plot([16, 16], [-1.0, 2.6], color=INK, lw=1.4)
    label(ax, 8, -1.3, "fixed region: TupleSize() = 16 bytes", size=9.5, color=INK)
    label(ax, 19, -1.3, "\"Alice\" + NUL", size=9.5, color=INK)
    ax.annotate("", xy=(16.5, -0.75), xytext=(14.0, -0.75),
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.0,
                                connectionstyle="arc3,rad=0.4"))
    label(ax, 0, -2.5, "bytes shown in hex, little-endian; the double starts at offset 4, "
          "which is not a multiple of 8, so it must be read with memcpy", size=9, color=MUTED,
          ha="left")
    _finish(fig, "09-tuple-bytes.svg",
            "The lab's row (42, 3.14, \"Alice\") as the 22 bytes the Tuple stores. Each "
            "fixed-size column sits at the sum of the sizes before it (0, 4, 12). The VARCHAR "
            "column stores only an offset into the variable section, which starts right after the "
            "fixed region at byte 16.")


# ---------------------------------------------------------------------------
# Module 10: Volcano pull calls
# ---------------------------------------------------------------------------

def fig_volcano_calls() -> None:
    fig, ax = canvas((0, 30), (-0.6, 12.2), pad_in=(0.1, 0.1, 0.0, 0.05))
    lanes = {"Output": 3.0, "Filter (id > 2)": 13.0, "SeqScan": 23.0}
    for name, x in lanes.items():
        label(ax, x, 11.6, name, weight="semibold", size=10.5)
        ax.plot([x, x], [0.4, 11.0], color=PALEGREY, lw=1.2, zorder=0)
    O, F, S = lanes.values()
    events = [
        (O, F, "Next()", INK, False),
        (F, S, "Next()", INK, False),
        (S, F, "id 1", AMBER, True),
        (F, S, "Next()", INK, False),
        (S, F, "id 2", AMBER, True),
        (F, S, "Next()", INK, False),
        (S, F, "id 3", TEAL, True),
        (F, O, "id 3: print", TEAL, True),
    ]
    y = 10.4
    for a, b, text, col, ret in events:
        ax.annotate("", xy=(b, y), xytext=(a, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3,
                                    ls=(0, (4, 2.5)) if ret else "-"))
        label(ax, (a + b) / 2, y + 0.38, text, size=9.4, color=col)
        y -= 1.2
    for yy in (8.0, 5.6):
        label(ax, 23.6, yy, "fails id > 2", size=9, color=AMBER, ha="left")
    label(ax, 1.0, 0.35, "one Next() at the top costs three Next() calls below it; "
          "nothing is stored between operators", size=9.2, color=MUTED, ha="left")
    _finish(fig, "10-volcano-calls.svg",
            "How the first output row is produced in the Output, Filter, SeqScan plan from the "
            "theory page. Calls (solid) go down; tuples (dashed) come back up one at a time. The "
            "Filter keeps pulling until a tuple passes, so rows 1 and 2 (amber) are rejected "
            "inside the Filter and only row 3 (teal) reaches the top. The next Output call "
            "resumes the scan at row 4.")


# ---------------------------------------------------------------------------
# Module 11: join costs and the concatenated tuple
# ---------------------------------------------------------------------------

def fig_join_costs() -> None:
    n = np.logspace(2, 7, 200)
    nlj = n * n
    hj = 2 * n
    smj = 2 * n * np.log2(n)
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    ax.loglog(n, nlj, color=AMBER, label="nested loop: N x M")
    ax.loglog(n, smj, color=SLATE, label="sort-merge: N log N + M log M")
    ax.loglog(n, hj, color=TEAL, label="hash join: N + M")
    ax.plot(1e6, 1e12, "o", color=AMBER, ms=5)
    ax.annotate("10^6 x 10^6 rows:\n10^12 pairs", xy=(1e6, 1e12), xytext=(1.5e2, 1e12),
                fontsize=10, color=AMBER, arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    ax.plot(1e6, 2e6, "o", color=TEAL, ms=5)
    ax.annotate("2 x 10^6 hash operations", xy=(1e6, 2e6), xytext=(4e4, 4e7), fontsize=10,
                color=TEAL, arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
    ax.set_xlabel("rows per input, N = M")
    ax.set_ylabel("basic steps (constants ignored)")
    ax.legend(loc="lower right")
    ax.set_xlim(1e2, 1e7)
    _finish(fig, "11-join-costs.svg",
            "The theory page's three asymptotic costs for two inputs of equal size, constant "
            "factors ignored. The nested-loop line climbs twice as steeply on this log-log plot: "
            "at a million rows each it needs about half a million times more steps than the hash join. "
            "Sort-merge pays a log factor over hashing for the sort, which it skips if its inputs "
            "arrive sorted.")


def fig_concat_tuple() -> None:
    fig, ax = canvas((-0.4, 26.4), (-3.6, 4.2), pad_in=(0.1, 0.1, 0.0, 0.05))
    left = [("id", 4, VIOLET_FILL, "1"), ("name off", 4, VIOLET_FILL, "0"),
            ("Alice\\0", 6, WASH, "")]
    right = [("emp_id", 4, TEAL_FILL, "1"), ("dept off", 4, TEAL_FILL, "0"),
             ("Eng\\0", 4, WASH, "")]
    x = 0.0
    for name, w, face, val in left + right:
        ax.add_patch(mpatches.Rectangle((x, 1.0), w, 1.4, facecolor=face, edgecolor="#ffffff",
                                        lw=1.2))
        label(ax, x + w / 2, 1.7, name if not val else f"{name} = {val}", size=9.4)
        x += w
    for k in range(0, 27, 2):
        label(ax, k, 0.65, str(k), size=8, color=MUTED, va="top")
    ax.plot([14, 14], [0.2, 3.0], color=INK, lw=1.4)
    label(ax, 7, 3.0, "left tuple: 14 bytes", size=10, weight="semibold")
    label(ax, 20, 3.0, "right tuple: 12 bytes", size=10, weight="semibold")
    # The wrong read.
    ax.add_patch(mpatches.Rectangle((8, 0.95), 4, 1.5, fill=False, edgecolor=AMBER, lw=1.8,
                                    ls=(0, (4, 2))))
    label(ax, 10, -1.15, "a combined schema reads emp_id at byte 8:\nthat is \"Alic\", not 1",
          size=9.4, color=AMBER)
    label(ax, 20, -1.15, "the right half starts at\n8 + len(\"Alice\") + 1 = 14", size=9.4,
          color=TEAL)
    ax.annotate("", xy=(14.1, 0.9), xytext=(17.0, -0.45),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0))
    label(ax, 0, -2.9, "byte offsets in the joined row (1, Alice) + (1, Eng)", size=9,
          color=MUTED, ha="left", style="italic")
    _finish(fig, "11-concat-tuple.svg",
            "Why a combined schema cannot read a raw concatenation. Each tuple keeps its variable "
            "section after its own fixed region, so the left tuple's string sits between the two "
            "fixed regions. A schema built from both column lists expects a 16-byte fixed region "
            "and reads garbage for the right columns; the right half really starts after the left "
            "tuple's last NUL.")


# ---------------------------------------------------------------------------
# Module 12: predicate pushdown
# ---------------------------------------------------------------------------

def fig_pushdown() -> None:
    d = Diagram(66)
    d.note(4, 62, "before", scale=0.85, color=INK)
    d.note(56, 62, "after pushdown", scale=0.85, color=INK)
    f0 = d.box(24, 52, "Filter  emp.id <= 1000", sub="keeps 10^3 of 10^6", w=34, h=11,
               kind="warn")
    j0 = d.box(24, 32, "Join", sub="in: 10^6 x 10^3", w=24, h=11)
    s0a = d.box(12, 12, "Scan employees", sub="10^6 rows", w=24, h=11)
    s0b = d.box(38, 12, "Scan departments", sub="10^3 rows", w=26, h=11)
    d.arrow(j0, f0)
    d.arrow(s0a, j0)
    d.arrow(s0b, j0)
    j1 = d.box(76, 52, "Join", sub="in: 10^3 x 10^3", w=24, h=11, kind="alt")
    f1 = d.box(63, 32, "Filter  emp.id <= 1000", sub="10^3 rows", w=34, h=11, kind="alt")
    s1a = d.box(64, 12, "Scan employees", sub="10^6 rows", w=24, h=11)
    s1b = d.box(90, 32, "Scan dept.", sub="10^3 rows", w=17, h=11)
    d.arrow(s1a, f1)
    d.arrow(f1, j1)
    d.arrow(s1b, j1)
    d.finish("12-pushdown.svg",
             "The theory page's example. The filter mentions only employees, so it can move below "
             "the join onto the employees side. The scan still reads 10^6 rows either way, but the "
             "join now sees 10^3 x 10^3 pairs instead of 10^6 x 10^3: a nested-loop join does "
             "10^6 comparisons instead of 10^9.")


# ---------------------------------------------------------------------------
# Module 13: selectivity under skew
# ---------------------------------------------------------------------------

def fig_selectivity_skew() -> None:
    v = np.arange(1, 1001)
    w = 1.0 / v                      # Zipf(1) frequencies over the values 1..1000
    true_lt = np.concatenate([[0.0], np.cumsum(w)[:-1]]) / w.sum()   # P(col < v)
    est_uniform = (v - 1) / (1000 - 1 + 1.0)
    # A 10-bucket equi-width histogram, assuming uniformity inside each bucket.
    edges = np.arange(1, 1002, 100)
    counts = np.array([w[(v >= lo) & (v < hi)].sum() for lo, hi in zip(edges, edges[1:])])
    counts /= counts.sum()
    est_hist = np.empty_like(true_lt)
    for k, val in enumerate(v):
        b = min((val - 1) // 100, 9)
        est_hist[k] = counts[:b].sum() + counts[b] * (val - edges[b]) / 100.0
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    ax.plot(v, true_lt, color=INK, label="true fraction with col < v")
    ax.plot(v, est_uniform, color=AMBER, label="min/max formula (uniform)")
    ax.plot(v, est_hist, color=TEAL, ls="--", label="10-bucket equi-width histogram")
    k = 99   # v = 100
    ax.plot(v[k], true_lt[k], "o", color=INK, ms=4)
    ax.plot(v[k], est_uniform[k], "o", color=AMBER, ms=4)
    ax.annotate(f"v = 100: true {true_lt[k]:.2f}, uniform {est_uniform[k]:.2f}",
                xy=(100, est_uniform[k]), xytext=(180, 0.12), fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("v  (column values 1 to 1000)")
    ax.set_ylabel("selectivity of col < v")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    _finish(fig, "13-selectivity-skew.svg",
            f"The module's LT formula on skewed data. The column holds the values 1 to 1000 with "
            f"frequency proportional to 1/v (a Zipf distribution), so small values are common. "
            f"For col < 100 the true selectivity is {true_lt[k]:.2f}, but the min/max formula "
            f"assumes uniform values and says {est_uniform[k]:.2f}, about {true_lt[k] / est_uniform[k]:.0f} "
            f"times too low. Ten histogram buckets already follow the curve far better.")


# ---------------------------------------------------------------------------
# Module 14: the query pipeline
# ---------------------------------------------------------------------------

def fig_query_pipeline() -> None:
    d = Diagram(72)
    d.note(50, 69, "SELECT id FROM employees WHERE dept_id = 1", ha="center", scale=0.9,
           color=INK)
    col = d.column(28, 64, [
        ("tokenize", "SELECT  id  FROM  employees\nWHERE  dept_id  =  1", "op"),
        ("parse into LogicalPlan", "table employees, cols [id],\nwhere dept_id EQ 1", "op"),
        ("BuildPlan", "resolve id -> col 0, dept_id -> col 1", "key"),
    ], w=46, h=14, gap=6)
    out = d.box(78, 57, "Execute", sub="Init, Next until nullptr\nprints id: 1, 3, 6", w=34, h=14)
    proj = d.box(78, 37, "Projector [0]", sub="keeps column 0", w=34, h=12, kind="alt")
    scan = d.box(78, 17, "InMemorySeqScan", sub="filter col 1 == 1", w=34, h=12, kind="alt")
    d.arrow(scan, proj, label="rows")
    d.arrow(proj, out, label="rows")
    d.arrow(col[2], proj)
    d.finish("14-query-pipeline.svg",
             "The lab's second query through the stages it implements. The parser only records "
             "names; BuildPlan resolves them against the schema and wires two Volcano operators "
             "together (teal), with the WHERE clause evaluated inside the scan. Execution then "
             "calls Next() on the Projector, which pulls rows from the scan until it returns "
             "nullptr.")


FIGURES = [
    fig_raii_lifetimes,
    fig_move_steal,
    fig_free_list,
    fig_slotted_page,
    fig_buffer_pool_trace,
    fig_bplus_split,
    fig_extendible_hash,
    fig_tuple_bytes,
    fig_volcano_calls,
    fig_join_costs,
    fig_concat_tuple,
    fig_pushdown,
    fig_selectivity_skew,
    fig_query_pipeline,
]


def main(argv: list[str]) -> None:
    wanted = set(argv)
    for fn in FIGURES:
        if wanted and not any(w in fn.__name__ for w in wanted):
            continue
        fn()


if __name__ == "__main__":
    main(sys.argv[1:])
