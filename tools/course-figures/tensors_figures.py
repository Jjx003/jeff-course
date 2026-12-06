#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the figures for the Introduction to Tensors course.

Run with:

    uv run tools/course-figures/tensors_figures.py

Figures are written as SVG into `static/courses/tensors/`.

Every number in a figure comes from the module text or is recomputed here:
the strides and offsets from the formulas in module 1, the matmul and
broadcasting examples from modules 2 and 3, the activation and loss curves
from their closed forms, the training curve by re-running module 6's lab
exactly as specified (same seeds, same learning rate), and the autograd values
by evaluating module 7's example expression by hand.

The look (palette, caption band, diagramkit wiring) follows
`gpu_fundamentals_figures.py`, so the two courses' figures read as one set.
Diagrams are checked mechanically as they are written; any overflow, overlap
or caption problem prints a line starting with "!". Set FIG_PREVIEW_DIR to
also write PNGs while iterating.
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
OUT = HERE.parents[1] / "static" / "courses" / "tensors"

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
    print(f"wrote static/courses/tensors/{name}")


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
# Module 1: strides and views
# ---------------------------------------------------------------------------

def fig_strides_offset() -> None:
    """Shape (2,3,4) in its flat buffer; the jumps that reach index (1,2,1)."""
    fig, ax = canvas((-0.6, 24.6), (-4.2, 6.4), pad_in=(0.1, 0.1, 0.0, 0.05))
    target = 1 * 12 + 2 * 4 + 1
    for k in range(24):
        i0, rem = divmod(k, 12)
        i1, i2 = divmod(rem, 4)
        face = VIOLET_FILL if i0 == 1 else WASH
        edge = SOFTGREY
        if k == target:
            face, edge = VIOLET, VIOLET
        cell(ax, k, 0, k, face=face, edge=edge, size=9.5,
             color="#ffffff" if k == target else INK)
        # Thicker separators every 4 (axis 1) and every 12 (axis 0).
    for k in range(0, 25, 4):
        ax.plot([k, k], [-0.08, 1.08], color=MUTED if k % 12 else INK,
                linewidth=1.2 if k % 12 else 2.0, zorder=5)
    label(ax, -0.5, 5.9, "flat buffer, offsets 0 to 23", size=10, color=MUTED, ha="left")

    # Jumps above the strip: 0 -> 12 -> 20 -> 21.
    hops = [(0, 12, "+1 x 12", -0.32), (12, 20, "+2 x 4", -0.5), (20, 21, "+1 x 1", -1.4)]
    ys = [4.6, 3.35, 2.6]
    for (s, e, text, rad), ty in zip(hops, ys):
        arc(ax, (s + 0.5, 1.05), (e + 0.5, 1.05), rad=rad)
        label(ax, (s + e) / 2 + 0.5, ty, text, size=10.5, color=VIOLET, weight="semibold")

    # Axis brackets below the strip.
    def bracket(x0, x1, y, text, color=MUTED, size=9.5):
        ax.plot([x0 + 0.06, x0 + 0.06, x1 - 0.06, x1 - 0.06], [y + 0.35, y, y, y + 0.35],
                color=color, linewidth=0.9)
        label(ax, (x0 + x1) / 2, y - 0.45, text, size=size, color=color)

    for i1 in range(3):
        bracket(i1 * 4, i1 * 4 + 4, -0.55, f"i1={i1}")
        bracket(12 + i1 * 4, 12 + i1 * 4 + 4, -0.55, f"i1={i1}")
    bracket(0, 12, -2.0, "i0 = 0  (12 elements)", color=INK, size=10)
    bracket(12, 24, -2.0, "i0 = 1  (12 elements)", color=INK, size=10)
    label(ax, 12, -3.55, "offset(1, 2, 1) = 1 x 12 + 2 x 4 + 1 x 1 = 21", size=11,
          color=VIOLET, weight="semibold")
    _finish(fig, "01-strides-offset.svg",
            "A tensor of shape (2, 3, 4) is one flat run of 24 numbers. Its strides (12, 4, 1) "
            "say how far one step along each axis moves in that run: a step along axis 0 skips a "
            "whole 3 x 4 block (12), a step along axis 1 skips one row of 4, and a step along "
            "axis 2 moves to the next element. Index (1, 2, 1) is therefore three jumps from the "
            "start, and lands on offset 21.")


def fig_transpose_view() -> None:
    """One buffer, two views: (2,3) with strides (3,1), its transpose with (1,3)."""
    fig, ax = canvas((0, 25), (-1.2, 7.6), pad_in=(0.1, 0.1, 0.0, 0.05))
    shades = ["#ede9f6", "#ddd4ee", "#c9bce4", "#b3a1d6", "#9c86c7", "#8b74b8"]
    inks = [INK, INK, INK, INK, "#ffffff", "#ffffff"]
    data = [1, 2, 3, 4, 5, 6]

    # Left: the (2,3) view.
    lx, ty = 1.0, 6.2
    label(ax, lx + 1.5 * 1.3, ty + 0.75, "view A: shape (2, 3)", size=10.5, weight="semibold")
    for r in range(2):
        for c in range(3):
            off = r * 3 + c
            cell(ax, lx + c * 1.3, ty - (r + 1) * 1.3, data[off], w=1.3, h=1.3,
                 face=shades[off], color=inks[off], edge="#ffffff", size=11)
    label(ax, lx + 1.95, ty - 3.2, "strides (3, 1)", size=10, color=MUTED)
    label(ax, lx + 1.95, ty - 3.85, "A[r, c] at 3r + c", size=10, color=MUTED)

    # Right: the transposed (3,2) view.
    rx = 19.2
    label(ax, rx + 1.3, ty + 0.75, "view A.T: shape (3, 2)", size=10.5, weight="semibold")
    for r in range(3):
        for c in range(2):
            off = r * 1 + c * 3
            cell(ax, rx + c * 1.3, ty - (r + 1) * 1.3, data[off], w=1.3, h=1.3,
                 face=shades[off], color=inks[off], edge="#ffffff", size=11)
    label(ax, rx + 1.3, ty - 4.5, "strides (1, 3)", size=10, color=MUTED)
    label(ax, rx + 1.3, ty - 5.15, "A.T[r, c] at r + 3c", size=10, color=MUTED)

    # Middle: the one buffer both views read.
    bx, by = 8.6, 2.9
    label(ax, bx + 3.9, by + 2.0, "one buffer, never copied", size=10.5, weight="semibold")
    for k in range(6):
        cell(ax, bx + k * 1.3, by, data[k], w=1.3, h=1.3, face=shades[k], color=inks[k],
             edge="#ffffff", size=11)
        label(ax, bx + k * 1.3 + 0.65, by - 0.45, str(k), size=9, color=MUTED)
    label(ax, bx + 3.9, by - 1.15, "offset", size=9, color=MUTED)
    ax.annotate("", xy=(bx - 0.1, by + 0.65), xytext=(lx + 3 * 1.3 + 0.25, ty - 1.3),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0))
    ax.annotate("", xy=(bx + 6 * 1.3 + 0.1, by + 0.65), xytext=(rx - 0.25, ty - 1.95),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0))
    _finish(fig, "01-transpose-view.svg",
            "A transpose is a change of metadata, not of data. Both views read the same six "
            "numbers; the shading marks each number's place in the buffer. Swapping the shape "
            "(2, 3) to (3, 2) and the strides (3, 1) to (1, 3) is enough to make A.T[r, c] land on "
            "the element A[c, r]. The transposed view is no longer contiguous: walking along its "
            "last axis jumps 3 elements at a time.")


# ---------------------------------------------------------------------------
# Module 2: matmul
# ---------------------------------------------------------------------------

def fig_matmul_shapes() -> None:
    """A (2x3) @ B (3x2) = C (2x2), with C[1,0] = row 1 of A . column 0 of B."""
    fig, ax = canvas((0, 22), (-0.6, 10.2), pad_in=(0.1, 0.1, 0.0, 0.05))
    s = 1.35
    A = [[1, 2, 3], [4, 5, 6]]
    B = [[7, 8], [9, 10], [11, 12]]
    C = [[58, 64], [139, 154]]
    ax0, ay0 = 2.2, 4.4          # A top-left
    bx0, by0 = ax0 + 3 * s + 1.2, 9.1   # B top-left (above C)
    cx0, cy0 = bx0, ay0          # C top-left
    facesA = [[WASH] * 3, [VIOLET_FILL] * 3]
    facesB = [[TEAL_FILL, WASH] for _ in range(3)]
    facesC = [[WASH, WASH], [VIOLET, WASH]]
    colorsC = [[INK, INK], ["#ffffff", INK]]
    grid(ax, ax0, ay0, A, w=s, h=s, faces=facesA, size=11)
    grid(ax, bx0, by0, B, w=s, h=s, faces=facesB, size=11)
    grid(ax, cx0, cy0, C, w=s, h=s, faces=facesC, colors=colorsC, size=11)
    # Outline the highlighted row and column.
    ax.add_patch(mpatches.Rectangle((ax0, ay0 - 2 * s), 3 * s, s, fill=False, edgecolor=VIOLET,
                                    linewidth=1.8, zorder=6))
    ax.add_patch(mpatches.Rectangle((bx0, by0 - 3 * s), s, 3 * s, fill=False, edgecolor=TEAL,
                                    linewidth=1.8, zorder=6))
    label(ax, ax0 + 1.5 * s, ay0 + 0.55, "A  (2, 3)", weight="semibold")
    label(ax, bx0 + 2 * s + 0.35, by0 - 1.5 * s, "B  (3, 2)", weight="semibold", ha="left")
    label(ax, cx0 + 2 * s + 0.35, cy0 - s, "C = AB  (2, 2)", weight="semibold", ha="left")
    # Equation on the right.
    ex = 15.6
    label(ax, ex, 9.0, "C[1, 0] = row 1 of A", size=10.5, ha="left", color=INK,
          weight="semibold")
    label(ax, ex, 8.15, "   dotted with column 0 of B", size=10.5, ha="left", color=INK,
          weight="semibold")
    label(ax, ex, 7.3, "= 4 x 7 + 5 x 9 + 6 x 11", size=10.5, ha="left", color=MUTED)
    label(ax, ex, 6.45, "= 28 + 45 + 66 = 139", size=10.5, ha="left", color=MUTED)
    label(ax, ex, 4.3, "shapes:  (2, 3) @ (3, 2)", size=10.5, ha="left", color=INK)
    label(ax, ex, 3.45, "inner 3 = 3 is summed out,", size=10.5, ha="left", color=MUTED)
    label(ax, ex, 2.6, "outer 2 and 2 remain: (2, 2)", size=10.5, ha="left", color=MUTED)
    label(ax, ex, 1.0, "work: 2 x 2 outputs x 3 terms", size=10.5, ha="left", color=MUTED)
    label(ax, ex, 0.15, "= 12 multiply-adds", size=10.5, ha="left", color=MUTED)
    _finish(fig, "02-matmul-shapes.svg",
            "The lab's worked example laid out the classic way, with B above C so that every "
            "output sits at the crossing of the row of A and the column of B that produce it. "
            "The shaded row and column give C[1, 0] = 139. Every one of the m x n outputs is a "
            "k-term dot product, which is where the m n k cost comes from.")


def fig_loop_order() -> None:
    """Which addresses of B the innermost loop touches, ijk versus ikj."""
    n = 4
    fig, ax = canvas((-5.6, 17.2), (-0.9, 8.4), pad_in=(0.05, 0.1, 0.0, 0.05))
    rows = [
        (5.6, "ijk:  inner loop over l", "B[0,j], B[1,j], B[2,j], B[3,j]",
         [0 * n + 1, 1 * n + 1, 2 * n + 1, 3 * n + 1], AMBER, AMBER_FILL,
         "stride n = 4: each read lands on a new stretch of memory"),
        (1.6, "ikj:  inner loop over j", "B[l,0], B[l,1], B[l,2], B[l,3]",
         [1 * n + j for j in range(n)], TEAL, TEAL_FILL,
         "stride 1: four neighbours, one stretch of memory"),
    ]
    for y, name, reads, offs, col, fill, verdict in rows:
        label(ax, -5.4, y + 1.6, name, ha="left", size=10.5, weight="semibold")
        label(ax, -5.4, y + 0.5, reads, ha="left", size=9.5, color=MUTED)
        for k in range(n * n):
            hit = k in offs
            cell(ax, k, y, k if not hit else offs.index(k) + 1,
                 face=col if hit else WASH, edge="#ffffff" if hit else SOFTGREY,
                 color="#ffffff" if hit else SOFTGREY, size=9.5,
                 weight="semibold" if hit else "normal")
        for k in range(0, n * n + 1, n):
            ax.plot([k, k], [y - 0.05, y + 1.05], color=MUTED, linewidth=1.4, zorder=5)
        for a, b in zip(offs, offs[1:]):
            if b - a > 1:
                arc(ax, (a + 0.5, y + 1.05), (b + 0.5, y + 1.05), rad=-0.5, color=col, lw=1.2)
        label(ax, 0, y - 0.55, verdict, ha="left", size=9.5, color=col)
    for r in range(n):
        ax.plot([r * n + 0.1, r * n + 0.1, r * n + n - 0.1, r * n + n - 0.1],
                [0.35, 0.1, 0.1, 0.35], color=MUTED, lw=0.8)
        label(ax, r * n + 2, -0.3, f"row {r} of B", size=9, color=MUTED)
    _finish(fig, "02-loop-order.svg",
            "B is a 4 x 4 matrix stored row by row (cells are offsets; numbers in the coloured "
            "cells give the order of the reads). With the ijk order the innermost loop walks down "
            "a column of B, so consecutive reads are a whole row apart. Reordering to ikj makes "
            "the innermost loop walk along a row, so consecutive reads are neighbours in memory "
            "and share cache lines.")


# ---------------------------------------------------------------------------
# Module 3: broadcasting
# ---------------------------------------------------------------------------

def fig_broadcast_align() -> None:
    """Right-alignment of (4,1,6) with (5,6), and the row + column example."""
    fig, ax = canvas((0, 26), (-1.3, 9.0), pad_in=(0.1, 0.1, 0.0, 0.05))
    # Left: the alignment table.
    x0, w = 2.6, 2.1
    label(ax, x0 + 1.5 * w, 8.4, "align from the right", weight="semibold")
    rows = [("A", [4, 1, 6], [False, False, False]),
            ("B", ["1", 5, 6], [True, False, False]),
            ("out", [4, 5, 6], [False, False, False])]
    for r, (name, dims, padded) in enumerate(rows):
        y = 6.4 - r * 1.9 if r < 2 else 6.4 - 2 * 1.9 - 0.5
        label(ax, x0 - 0.4, y + 0.6, name, ha="right", weight="semibold")
        for c, (d, pad) in enumerate(zip(dims, padded)):
            stretched = (r == 0 and c == 1) or (r == 1 and c == 0)
            face = AMBER_FILL if stretched else (VIOLET_FILL if r == 2 else WASH)
            edge = AMBER if stretched else SOFTGREY
            cell(ax, x0 + c * w, y, d, w=w, h=1.2, face=face, edge=edge,
                 color=SOFTGREY if pad else INK, ls=(0, (3, 2)) if pad else "-", size=11)
    ax.plot([x0 - 0.2, x0 + 3 * w + 0.2], [6.4 - 2 * 1.9 + 1.55] * 2, color=INK, lw=1.0)
    for c, text in enumerate(["4 vs 1:\nstretch B", "1 vs 5:\nstretch A", "6 = 6:\nkeep"]):
        label(ax, x0 + c * w + w / 2, -0.35, text, size=9, color=MUTED)
    label(ax, x0 + 3 * w + 0.35, 6.4 - 1.9 + 0.6, "missing axis\npadded with 1", size=9,
          color=SOFTGREY, ha="left", style="italic")

    # Right: (1,3) + (2,1) -> (2,3), with the stretched copies ghosted.
    s = 1.25
    rx = 14.6
    label(ax, rx + 5.0, 8.4, "row (1, 3) + column (2, 1) = (2, 3)", weight="semibold")
    row, col = [1, 2, 3], [10, 20]
    ry = 7.3
    for c in range(3):
        cell(ax, rx + c * s, ry - s, row[c], w=s, h=s, face=VIOLET_FILL, size=10.5)
        cell(ax, rx + c * s, ry - 2 * s, row[c], w=s, h=s, face="none", edge=SOFTGREY,
             color=SOFTGREY, ls=(0, (3, 2)), size=10.5)
    label(ax, rx + 1.5 * s, ry - 2 * s - 0.5, "stride (0, 1)", size=9, color=MUTED)
    label(ax, rx + 4.3, ry - s, "+", size=14, color=MUTED)
    cx = rx + 5.1
    for r in range(2):
        cell(ax, cx, ry - (r + 1) * s, col[r], w=s, h=s, face=TEAL_FILL, size=10.5)
        for c in (1, 2):
            cell(ax, cx + c * s, ry - (r + 1) * s, col[r], w=s, h=s, face="none",
                 edge=SOFTGREY, color=SOFTGREY, ls=(0, (3, 2)), size=10.5)
    label(ax, cx + 1.5 * s, ry - 2 * s - 0.5, "stride (1, 0)", size=9, color=MUTED)
    label(ax, cx + 1.5 * s, ry - 2 * s - 1.35, "=", size=14, color=MUTED)
    oy = ry - 2 * s - 2.0
    out = [[11, 12, 13], [21, 22, 23]]
    grid(ax, cx, oy, out, w=s, h=s, faces=[[WASH] * 3] * 2, size=10.5)
    label(ax, cx - 0.35, oy - s, "out", ha="right", weight="semibold")
    label(ax, rx + 0.4, oy - 1.3 * s, "dashed cells are\nnever stored", size=9,
          color=SOFTGREY, ha="center", style="italic")
    _finish(fig, "03-broadcast-align.svg",
            "Left: shapes are compared from the right, after padding the shorter one with "
            "leading 1s. In each column the sizes must match or one of them must be 1, which is "
            "stretched (amber). Right: the lab's row-plus-column example. The dashed copies are "
            "what broadcasting behaves as if it had; a stride of 0 along the stretched axis is "
            "how it reads them without storing them.")


# ---------------------------------------------------------------------------
# Module 4: activations
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fig_activations() -> None:
    x = np.linspace(-5, 5, 801)
    s = _sigmoid(x)
    t = np.tanh(x)
    r = np.maximum(0, x)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 3.3))
    a1.plot(x, r, color=VIOLET, label="ReLU")
    a1.plot(x, s, color=AMBER, label="sigmoid")
    a1.plot(x, t, color=TEAL, label="tanh")
    a1.set_ylim(-1.25, 2.6)
    a1.set_xlim(-5, 5)
    a1.set_title("activation f(x)")
    a1.set_xlabel("x")
    a1.legend(loc="upper left")
    ds = s * (1 - s)
    dt = 1 - t ** 2
    dr = (x > 0).astype(float)
    a2.plot(x[x < 0], dr[x < 0], color=VIOLET)
    a2.plot(x[x > 0], dr[x > 0], color=VIOLET, label="ReLU'")
    a2.plot(x, ds, color=AMBER, label="sigmoid'")
    a2.plot(x, dt, color=TEAL, label="tanh'")
    a2.set_ylim(-0.08, 1.18)
    a2.set_xlim(-5, 5)
    a2.set_title("derivative f'(x)")
    a2.set_xlabel("x")
    a2.annotate("peak 0.25", xy=(0, 0.25), xytext=(1.3, 0.42), fontsize=10, color=AMBER,
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    a2.annotate("sigmoid'(4) = 0.018", xy=(4, 0.0177), xytext=(1.2, 0.62), fontsize=10,
                color=AMBER, arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    a2.legend(loc="upper left")
    _finish(fig, "04-activations.svg",
            "The three activations of the lab (left) and their derivatives (right). ReLU's "
            "derivative is exactly 1 for every positive input. Sigmoid's never exceeds 0.25 and "
            "tanh's never exceeds 1, and both fall towards 0 as |x| grows: at x = 4 the sigmoid "
            "passes back less than 2% of the gradient it receives. That fall-off is the "
            "saturation the theory page calls the vanishing-gradient problem.")


# ---------------------------------------------------------------------------
# Module 5: losses
# ---------------------------------------------------------------------------

def fig_loss_vs_logit() -> None:
    """One example with label y = 1 and prediction p = sigmoid(z)."""
    z = np.linspace(-6, 6, 801)
    p = _sigmoid(z)
    bce = np.log1p(np.exp(-z))
    mse = (p - 1) ** 2
    g_bce = np.abs(p - 1)                 # |dBCE/dz| = 1 - p
    g_mse = np.abs(2 * (p - 1) * p * (1 - p))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 3.3))
    a1.plot(z, bce, color=TEAL, label="BCE")
    a1.plot(z, mse, color=AMBER, label="MSE")
    a1.set_title("loss, label y = 1")
    a1.set_xlabel("logit z  (prediction p = sigmoid(z))")
    a1.set_xlim(-6, 6)
    a1.legend(loc="upper right")
    a2.plot(z, g_bce, color=TEAL, label="BCE")
    a2.plot(z, g_mse, color=AMBER, label="MSE")
    a2.set_title("gradient size |dL/dz|")
    a2.set_xlabel("logit z")
    a2.set_xlim(-6, 6)
    a2.set_ylim(-0.03, 1.1)
    zz = -6.0
    pz = 1 / (1 + math.exp(-zz))
    a2.annotate(f"z = -6: BCE {1 - pz:.3f}", xy=(zz, 1 - pz), xytext=(-5.7, 0.55),
                fontsize=10, color=TEAL, arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
    gm = 2 * (1 - pz) * pz * (1 - pz)
    a2.annotate(f"MSE {gm:.3f}", xy=(zz, gm), xytext=(-4.6, 0.3), fontsize=10, color=AMBER,
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    a2.legend(loc="upper right")
    _finish(fig, "05-loss-vs-logit.svg",
            "Both losses for a single example whose label is 1, plotted against the logit z that "
            "a sigmoid turns into the prediction p. When the model is confidently wrong (z far "
            "below 0), BCE keeps a gradient near 1 with respect to z, while MSE's gradient "
            "collapses because it is multiplied by the sigmoid's own derivative p(1 - p). At "
            "z = -6 the BCE gradient is about 200 times larger.")


# ---------------------------------------------------------------------------
# Module 6: manual gradients
# ---------------------------------------------------------------------------

def _module6_run():
    """Module 6's lab, run exactly as problem.md specifies."""
    np.random.seed(42)
    N, D = 50, 2
    X = np.random.randn(N, D)
    true_W = np.array([[2.0], [-1.0]])
    true_b = np.array([0.5])
    noise = 0.1 * np.random.randn(N, 1)
    y = X @ true_W + true_b + noise
    np.random.seed(42)
    W = np.random.randn(D, 1)
    b = np.zeros(1)
    losses, path = [], [W.flatten().copy()]
    for _ in range(100):
        yp = X @ W + b
        losses.append(float(np.mean((yp - y) ** 2)))
        d = (2 / N) * (yp - y)
        W -= 0.1 * (X.T @ d)
        b -= 0.1 * float(d.sum())
        path.append(W.flatten().copy())
    return X, y, np.array(losses), np.array(path), W, b


def fig_training_curve() -> None:
    X, y, losses, path, W, b = _module6_run()
    assert f"{losses[0]:.4f}" == "2.2791" and f"{losses[99]:.4f}" == "0.0100", losses[[0, 99]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    steps = np.arange(100)
    a1.semilogy(steps, losses, color=VIOLET)
    for s in (0, 50, 99):
        a1.plot(s, losses[s], "o", color=VIOLET, ms=5)
    a1.annotate(f"step 0: {losses[0]:.4f}", xy=(0, losses[0]), xytext=(12, 1.4), fontsize=10,
                color=INK)
    a1.annotate(f"steps 50 and 99: {losses[50]:.4f}", xy=(50, losses[50]), xytext=(33, 0.03),
                fontsize=10, color=INK)
    a1.set_title("training loss (log scale)")
    a1.set_xlabel("step")
    a1.set_xlim(-4, 104)
    # Right: the weight path over contours of the loss with b at its best value.
    w1 = np.linspace(-0.2, 2.6, 160)
    w2 = np.linspace(-1.6, 0.6, 140)
    G1, G2 = np.meshgrid(w1, w2)
    Ws = np.stack([G1.ravel(), G2.ravel()])          # (2, M)
    resid = y - X @ Ws                               # (N, M)
    best_b = resid.mean(axis=0)
    Lgrid = ((resid - best_b) ** 2).mean(axis=0).reshape(G1.shape)
    a2.contour(G1, G2, Lgrid, levels=[0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.4], colors=PALEGREY,
               linewidths=0.9)
    a2.plot(path[:, 0], path[:, 1], "-", color=VIOLET, lw=1.6)
    a2.plot(path[::5, 0], path[::5, 1], "o", color=VIOLET, ms=3)
    a2.plot(path[0, 0], path[0, 1], "o", color=AMBER, ms=6)
    a2.annotate("start", xy=path[0], xytext=(path[0, 0] - 0.05, path[0, 1] + 0.22),
                fontsize=10, color=AMBER)
    a2.plot(2.0, -1.0, "*", color=TEAL, ms=12)
    a2.annotate("true W (2, -1)", xy=(2.0, -1.0), xytext=(1.15, -1.45), fontsize=10, color=TEAL)
    a2.set_title("path of W = (w1, w2)")
    a2.set_xlabel("w1")
    a2.set_ylabel("w2")
    a2.set_xlim(-0.2, 2.6)
    a2.set_ylim(-1.6, 0.6)
    _finish(fig, "06-training-curve.svg",
            f"Module 6's lab re-run exactly as specified (seed 42, learning rate 0.1, 100 steps). "
            f"Left: the loss falls from {losses[0]:.4f} to the noise floor, {losses[50]:.4f}, "
            f"within about 50 steps. That floor is the variance of the noise added to y, 0.1^2 = "
            f"0.01, which no straight line can remove. Right: the weights head almost straight for the true W, one dot every 5 "
            f"steps, ending at ({W[0, 0]:.4f}, {W[1, 0]:.4f}). Contours show the loss with b at "
            f"its best value for each W.")


def fig_backward_graph() -> None:
    d = Diagram(86)
    y_f = 66
    x = d.box(10, y_f + 7, "X", sub="(N, D) data", w=16, h=11, kind="inert")
    w = d.box(10, y_f - 9, "W", sub="(D, 1)", w=16, h=11, kind="key")
    mm = d.box(34, y_f, "Z = XW", sub="(N, 1)", w=18, h=12)
    add = d.box(58, y_f, "y_hat = Z + b", sub="(N, 1)", w=22, h=12)
    loss = d.box(87, y_f, "L = MSE", sub="scalar", w=20, h=12)
    d.arrow(x, mm)
    d.arrow(w, mm)
    d.arrow(mm, add)
    d.arrow(add, loss)
    bb = d.box(58, y_f + 15, "b", sub="(1,)", w=12, h=9, kind="key")
    d.arrow(bb, add)
    # Backward: one upstream gradient, three local rules.
    g_loss = d.box(87, 30, "delta = dL/dy_hat", sub="(2/N)(y_hat - y), (N, 1)", w=24, h=12,
                   kind="alt")
    g_w = d.box(42, 38, "dL/dW = X.T @ delta", sub="(D, 1), like W", w=30, h=11, kind="alt")
    g_b = d.box(42, 22, "dL/db = sum(delta)", sub="scalar, like b", w=30, h=11, kind="alt")
    g_x = d.box(42, 6, "dL/dX = delta @ W.T", sub="(N, D), for a layer below", w=30, h=11,
                kind="inert")
    d.arrow(loss, g_loss, color=TEAL, dashed=True)
    for g in (g_w, g_b, g_x):
        d.arrow(g_loss, g, color=TEAL, dashed=True)
    d.note(2, 27, "backward\n(dashed)", scale=0.8, italic=True, color=TEAL)
    d.finish("06-backward-graph.svg",
             "The lab's linear layer as a graph. The forward pass runs left to right along the "
             "top. The backward pass starts from delta, the loss gradient with respect to the "
             "predictions, and the layer's three local rules turn it into one gradient per "
             "input, each the same shape as the variable it belongs to. dL/dX is not used to "
             "train this single layer; it is what a layer below would receive.")


# ---------------------------------------------------------------------------
# Module 7: scalar autograd
# ---------------------------------------------------------------------------

def fig_autograd_graph() -> None:
    a, b, c = 2.0, -3.0, 10.0
    t1 = a * b
    t2 = t1 + c
    L = t2 ** 2
    gL = 1.0
    gt2 = 2 * t2 * gL
    gt1 = gt2
    gc = gt2
    ga = b * gt1
    gb = a * gt1
    assert (L, ga, gb, gc) == (16.0, -24.0, 16.0, 8.0)
    d = Diagram(58)

    def node(xx, yy, name, val, grad, kind="op", w=18):
        return d.box(xx, yy, f"{name} = {val:g}", sub=f"grad {grad:g}", w=w, h=12, kind=kind)

    na = node(10, 46, "a", a, ga, "key")
    nb = node(10, 26, "b", b, gb, "key")
    nc = node(38, 8, "c", c, gc, "key")
    n1 = node(38, 36, "t1 = a*b", t1, gt1, w=22)
    n2 = node(64, 22, "t2 = t1+c", t2, gt2, w=22)
    nL = node(88, 22, "L = t2^2", L, gL, w=20)
    d.arrow(na, n1)
    d.arrow(nb, n1)
    d.arrow(n1, n2)
    d.arrow(nc, n2)
    d.arrow(n2, nL)
    d.note(50, 54, "forward values on top, gradients dL/d(node) below", ha="center",
           scale=0.8, italic=True)
    d.finish("07-autograd-graph.svg",
             "The lab's example L = (a b + c)^2 as the graph the Value class records. Read the "
             "top line of each box left to right for the forward pass. Read the grad lines right "
             "to left for backward: L seeds 1; pow sends 2 t2 = 8; add copies 8 to both inputs; "
             "mul sends each input the other input times 8, so a gets -3 x 8 = -24 and b gets "
             "2 x 8 = 16.")


# ---------------------------------------------------------------------------
# Module 8: unbroadcasting
# ---------------------------------------------------------------------------

def fig_unbroadcast() -> None:
    fig, ax = canvas((0, 26), (-1.2, 7.8), pad_in=(0.1, 0.1, 0.0, 0.05))
    s = 1.2
    dC = [[1, 2, 0, 1], [0, 1, 1, 1], [2, 0, 1, 1]]
    db = [sum(r[j] for r in dC) for j in range(4)]
    assert db == [3, 3, 2, 3]
    # Forward: b (4,) stretched to (3, 4).
    fx, ty = 1.0, 6.6
    label(ax, fx + 2 * s, ty + 0.6, "forward: b (4,) is read 3 times", weight="semibold", size=10.5)
    for c in range(4):
        cell(ax, fx + c * s, ty - s, f"b{c}", w=s, h=s, face=VIOLET_FILL, size=10)
        for r in (1, 2):
            cell(ax, fx + c * s, ty - (r + 1) * s, f"b{c}", w=s, h=s, face="none",
                 edge=SOFTGREY, color=SOFTGREY, ls=(0, (3, 2)), size=10)
    label(ax, fx + 2 * s, ty - 3 * s - 0.5, "C = A + b, shape (3, 4)", size=9.5, color=MUTED)
    # Backward: dC (3,4) summed over axis 0.
    bx = 12.2
    label(ax, bx + 2 * s, ty + 0.6, "backward: dC (3, 4)", weight="semibold", size=10.5)
    grid(ax, bx, ty, dC, w=s, h=s, faces=[[TEAL_FILL] * 4] * 3, size=10.5)
    for c in range(4):
        ax.annotate("", xy=(bx + c * s + s / 2, ty - 3 * s - 0.9),
                    xytext=(bx + c * s + s / 2, ty - 3 * s - 0.1),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0))
    oy = ty - 3 * s - 1.0
    for c in range(4):
        cell(ax, bx + c * s, oy - s, db[c], w=s, h=s, face=TEAL, edge="#ffffff",
             color="#ffffff", size=10.5, weight="semibold")
    label(ax, bx + 4 * s + 0.4, oy - s / 2, "db = dC.sum(axis=0)", ha="left", size=10,
          color=TEAL, weight="semibold")
    label(ax, bx + 4 * s + 0.4, oy - s / 2 - 0.8, "shape (4,), same as b", ha="left", size=9.5,
          color=MUTED)
    label(ax, bx + 4 * s + 0.4, ty - 1.2 * s, "each b[j] was used in\nall 3 rows, so its\n"
          "gradient is the sum\nof all 3 row gradients", ha="left", size=9.5, color=MUTED)
    _finish(fig, "08-unbroadcast.svg",
            "Why unbroadcasting is a sum. In the forward pass every element of b is added into "
            "all three rows of C. A value used three times receives three gradient "
            "contributions, so the backward pass sums the upstream gradient dC over the "
            "broadcast axis: [1+0+2, 2+1+0, 0+1+1, 1+1+1] = [3, 3, 2, 3], back in b's shape (4,).")


FIGURES = [
    fig_strides_offset,
    fig_transpose_view,
    fig_matmul_shapes,
    fig_loop_order,
    fig_broadcast_align,
    fig_activations,
    fig_loss_vs_logit,
    fig_training_curve,
    fig_backward_graph,
    fig_autograd_graph,
    fig_unbroadcast,
]


def main(argv: list[str]) -> None:
    wanted = set(argv)
    for fn in FIGURES:
        if wanted and not any(w in fn.__name__ for w in wanted):
            continue
        fn()


if __name__ == "__main__":
    main(sys.argv[1:])
