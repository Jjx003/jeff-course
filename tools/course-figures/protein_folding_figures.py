#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Protein Folding and Design course.

Run with:

    uv run tools/course-figures/protein_folding_figures.py

Figures are written as SVG into `static/courses/protein-folding/`. The PDB
structure renders already in that directory come from PDBe and are listed in
the course's FIGURES.md; this script does not touch them.

Every number plotted below is computed here — from the same closed form the
corresponding module states in prose, from the same sequences the module's
exercise operates on, or from a simulation with a fixed seed. Nothing is traced
or redrawn from a published figure, so a figure and its module text cannot
drift apart. Where a curve is a stated model rather than a measurement, the
caption says so in those words.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as _MplPath

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "protein-folding"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"
PINK = "#db2777"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)

_RAW_FIGURE = plt.figure


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    # A figure that sets `_manual_layout` has placed its own axes clear of the
    # caption band; tight_layout would otherwise ignore an axis-off panel's
    # text and let it run into the caption.
    manual = getattr(fig, "_manual_layout", False)
    if not manual and not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# ==========================================================================
# Block-diagram toolkit
#
# Same contract as the sibling course scripts: a canvas 100 units wide, white
# boxes, one stroke weight, one corner radius, and colour used only where it
# carries meaning. Geometry is absolute rather than proportional, because
# proportional padding is what makes a set of differently-sized boxes look
# subtly wrong.
# ==========================================================================

DRAW_CAPTIONS = True
DIAGRAM_W_IN = 7.2

PAPER = "#ffffff"
RULE = "#334155"
SOFT = "#94a3b8"
WASH = "#f1f5f9"

KINDS = {
    "op": (PAPER, RULE, INK),
    "key": ("#f2eff8", "#4a2b7a", INK),
    "alt": ("#ecf5f4", "#0f766e", INK),
    "warn": ("#fdf4e7", "#b45309", INK),
    "inert": (WASH, SOFT, MUTED),
    "ghost": ("none", SOFT, SOFT),
}

RADIUS = 1.15
STROKE = 0.9
LABEL_RISE = 1.5
SUB_DROP = 2.6
MARGIN = 3.5

PT_LABEL = 1.00
PT_SUB = 0.84
PT_EDGE = 0.80
PT_NOTE = 0.80


class Node:
    """A placed box. Exposes the anchor points arrows connect to."""

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def center(self):
        return (self.x, self.y)

    @property
    def left(self):
        return (self.x - self.w / 2, self.y)

    @property
    def right(self):
        return (self.x + self.w / 2, self.y)

    @property
    def top(self):
        return (self.x, self.y + self.h / 2)

    @property
    def bottom(self):
        return (self.x, self.y - self.h / 2)

    def _toward(self, other: "Node"):
        dx, dy = other.x - self.x, other.y - self.y
        if abs(dx) / max(self.w, 1e-6) >= abs(dy) / max(self.h, 1e-6):
            return self.right if dx >= 0 else self.left
        return self.top if dy >= 0 else self.bottom


class Diagram:
    """A block-diagram canvas 100 units wide and `height` units tall."""

    def __init__(self, height: float, *, width_in: float = DIAGRAM_W_IN,
                 caption_lines: int = 3) -> None:
        self.height = height
        self.pt = 1.78 * width_in
        drawn_in = width_in * (height + 2 * MARGIN) / (100.0 + 2 * MARGIN)
        band_in = (0.20 + 0.14 * caption_lines) if DRAW_CAPTIONS else 0.0
        fig_h = drawn_in + band_in
        fig = _RAW_FIGURE(figsize=(width_in, fig_h))
        ax = fig.add_axes((0, band_in / fig_h, 1, drawn_in / fig_h))
        ax._diagram = True
        ax.set_xlim(-MARGIN, 100 + MARGIN)
        ax.set_ylim(-MARGIN, height + MARGIN)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(BG)
        self.fig, self.ax = fig, ax
        self._fits: list = []

    def box(self, x: float, y: float, label: str, *, w: float = 30.0,
            h: float = 11.0, kind: str = "op", sub: str | None = None,
            z: int = 2) -> Node:
        fill, edge, ink = KINDS[kind]
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (x - w / 2 + RADIUS, y - h / 2 + RADIUS),
                w - 2 * RADIUS, h - 2 * RADIUS,
                boxstyle=f"round,pad={RADIUS},rounding_size={RADIUS}",
                linewidth=STROKE, facecolor=fill, edgecolor=edge,
                linestyle=(0, (4, 2.5)) if kind == "ghost" else "-",
                zorder=z,
            )
        )
        extra = 1.3 * (sub.count(chr(10)) if sub else 0)
        self._fits.append((self.ax.text(
            x, y + (LABEL_RISE + extra if sub else 0.0), label,
            ha="center", va="center", color=ink, zorder=z + 1,
            fontsize=self.pt * PT_LABEL, linespacing=1.3,
        ), Node(x, y, w, h)))
        if sub is not None:
            self._fits.append((self.ax.text(
                x, y - SUB_DROP - extra, sub, ha="center", va="center",
                color=SOFT if kind == "ghost" else MUTED, zorder=z + 1,
                fontsize=self.pt * PT_SUB, linespacing=1.25,
            ), Node(x, y, w, h)))
        return Node(x, y, w, h)

    def column(self, x: float, top: float, items, *, gap: float = 6.0,
               w: float = 32.0, h: float = 11.0, arrows: bool = True,
               labels=None) -> list:
        nodes, y = [], top - h / 2
        for item in items:
            label, sub, kind = (tuple(item) + (None, "op"))[:3] if isinstance(
                item, (tuple, list)) else (item, None, "op")
            nodes.append(self.box(x, y, label, sub=sub, kind=kind, w=w, h=h))
            y -= h + gap
        if arrows:
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                self.arrow(a, b, label=labels[i] if labels else None)
        return nodes

    def row(self, y: float, left: float, items, *, gap: float = 6.0,
            w: float = 22.0, h: float = 13.0, arrows: bool = True,
            labels=None) -> list:
        nodes, x = [], left + w / 2
        for item in items:
            label, sub, kind = (tuple(item) + (None, "op"))[:3] if isinstance(
                item, (tuple, list)) else (item, None, "op")
            nodes.append(self.box(x, y, label, sub=sub, kind=kind, w=w, h=h))
            x += w + gap
        if arrows:
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                self.arrow(a, b, label=labels[i] if labels else None)
        return nodes

    def arrow(self, src, dst, *, label: str | None = None,
              color: str | None = None, dashed: bool = False,
              curve: float = 0.0, shift: tuple = (0.0, 0.0),
              width: float = 1.0, z: int = 4) -> None:
        a = src._toward(dst) if isinstance(src, Node) else src
        b = dst._toward(src) if isinstance(dst, Node) else dst
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=self.pt * 0.8,
                linewidth=STROKE * width, color=color or RULE, zorder=z,
                shrinkA=0.0, shrinkB=0.0,
                linestyle=(0, (4, 2.5)) if dashed else "-",
                connectionstyle=f"arc3,rad={curve}",
            )
        )
        if label:
            mx, my = (a[0] + b[0]) / 2 + shift[0], (a[1] + b[1]) / 2 + shift[1]
            self.ax.text(
                mx, my, label, ha="center", va="center", color=MUTED,
                fontsize=self.pt * PT_EDGE, zorder=z + 1, linespacing=1.25,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def elbow(self, src: Node, dst: Node, *, x: float | None = None,
              y: float | None = None, label: str | None = None,
              color: str | None = None, dashed: bool = False,
              z: int = 4) -> None:
        if x is not None:
            a = src.right if x > src.x else src.left
            b = dst.right if x > dst.x else dst.left
            verts = [a, (x, a[1]), (x, b[1]), b]
        else:
            a = src.top if y > src.y else src.bottom
            b = dst.top if y > dst.y else dst.bottom
            verts = [a, (a[0], y), (b[0], y), b]
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                path=_MplPath(verts, [_MplPath.MOVETO] + [_MplPath.LINETO] * 3),
                arrowstyle="-|>", mutation_scale=self.pt * 0.8,
                linewidth=STROKE, color=color or RULE, zorder=z,
                linestyle=(0, (4, 2.5)) if dashed else "-",
            )
        )
        if label:
            mid = ((verts[1][0] + verts[2][0]) / 2, (verts[1][1] + verts[2][1]) / 2)
            self.ax.text(
                mid[0], mid[1], label, ha="center", va="center", color=MUTED,
                rotation=90 if x is not None else 0,
                fontsize=self.pt * PT_EDGE, zorder=z + 1,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def group(self, nodes, label: str | None = None, *, pad: float = 3.5,
              above: bool = True) -> None:
        x0 = min(n.x - n.w / 2 for n in nodes) - pad
        x1 = max(n.x + n.w / 2 for n in nodes) + pad
        y0 = min(n.y - n.h / 2 for n in nodes) - pad
        y1 = max(n.y + n.h / 2 for n in nodes) + pad
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0 + RADIUS, y0 + RADIUS), x1 - x0 - 2 * RADIUS,
                y1 - y0 - 2 * RADIUS,
                boxstyle=f"round,pad={RADIUS},rounding_size={RADIUS}",
                linewidth=0.8, facecolor="none", edgecolor=SOFT,
                linestyle=(0, (5, 3)), zorder=0,
            )
        )
        if label:
            self.ax.text(
                x0, y1 + 1.6 if above else y0 - 1.6, label,
                ha="left", va="bottom" if above else "top",
                color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1,
            )

    def note(self, x: float, y: float, s: str, *, ha: str = "left",
             va: str = "center", color: str = MUTED, italic: bool = False,
             scale: float = PT_NOTE, z: int = 5) -> None:
        self.ax.text(
            x, y, s, ha=ha, va=va, color=color, fontsize=self.pt * scale,
            zorder=z, linespacing=1.35, style="italic" if italic else "normal",
        )

    def title(self, s: str) -> None:
        self.ax.text(
            50, self.height - 1.5, s, ha="center", va="top", color=INK,
            fontsize=self.pt * PT_LABEL, zorder=5,
        )

    def brace(self, x0: float, x1: float, y: float, label: str, *,
              below: bool = True) -> None:
        tick = 1.4 if below else -1.4
        self.ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick],
                     color=SOFT, linewidth=0.8, zorder=1, clip_on=False)
        self.ax.text((x0 + x1) / 2, y + (-2.4 if below else 1.6), label,
                     ha="center", va="top" if below else "bottom",
                     color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1)

    def overflows(self) -> list:
        self.fig.canvas.draw()
        inv = self.ax.transData.inverted()
        bad = []
        for art, node in self._fits:
            bb = art.get_window_extent(
                self.fig.canvas.get_renderer()).transformed(inv)
            if bb.width > node.w - 2.5 or bb.height > node.h - 1.5:
                bad.append((art.get_text().replace(chr(10), " / "),
                            bb.width, bb.height, node.w, node.h))
        return bad

    def finish(self, name: str, caption: str) -> None:
        for text, tw, th, bw, bh in self.overflows():
            # Windows consoles default to cp1252, and box labels are full of
            # arrows and minus signs, so the warning is transliterated rather
            # than allowed to crash the run that produced it.
            safe = text.encode("ascii", "replace").decode("ascii")
            print(f"  ! {name}: {safe!r} needs {tw:.0f}x{th:.0f} "
                  f"but the box is {bw:.0f}x{bh:.0f}")
        if DRAW_CAPTIONS:
            self.fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED,
                          va="bottom", linespacing=1.5)
        path = OUT / name
        self.fig.savefig(path, format="svg")
        preview = os.environ.get("FIG_PREVIEW_DIR")
        if preview:
            self.fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
        plt.close(self.fig)
        print(f"wrote {path.relative_to(OUT.parents[2])}")


# ==========================================================================
# Shared course data — the same strings the exercises operate on.
# ==========================================================================

MB_FRAGMENT = "MGLSDGEWQLVLNVWGKVEADIPGHGQEVL"
HBB_FRAGMENT = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRL"

# The module 07 alignment, verbatim from its starter and solution scripts.
MSA = [
    "VLSPADKTNVKAAWGKVGAH",
    "VLSAEDKTNVKAAWAKVGAH",
    "VLSPGDKTNVKAEWGKVNAH",
    "VLSPADKTNVKAAWGKLGAH",
    "VLSPADKLDVKAAWGKVDAH",
    "ILSPADKTNVAAAWAKVGAH",
]

AA20 = "ACDEFGHIKLMNPQRSTVWY"

AA_NAME = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe", "G": "Gly",
    "H": "His", "I": "Ile", "K": "Lys", "L": "Leu", "M": "Met", "N": "Asn",
    "P": "Pro", "Q": "Gln", "R": "Arg", "S": "Ser", "T": "Thr", "V": "Val",
    "W": "Trp", "Y": "Tyr",
}

# Kyte & Doolittle (1982) hydropathy index, J. Mol. Biol. 157:105-132.
KD_HYDROPATHY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9,
    "R": -4.5,
}

# Mean residue volume in cubic angstrom, Zamyatnin (1972) Prog. Biophys.
# Mol. Biol. 24:107-123, as tabulated for the 20 standard residues.
AA_VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
    "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
    "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
    "Y": 193.6, "W": 227.8,
}

AA_CLASS = {
    **{c: "hydrophobic" for c in "AVLIMFW"},
    **{c: "polar" for c in "STNQY"},
    **{c: "positive" for c in "KRH"},
    **{c: "negative" for c in "DE"},
    **{c: "special" for c in "GPC"},
}

CLASS_COLOR = {
    "hydrophobic": AMBER,
    "polar": TEAL,
    "positive": BLUE,
    "negative": RED,
    "special": VIOLET,
}

# BLOSUM62, in the row/column order of AA20. Henikoff & Henikoff (1992).
_BLOSUM62_ROWS = """
A  4  0 -2 -1 -2  0 -2 -1 -1 -1 -1 -2 -1 -1 -1  1  0  0 -3 -2
C  0  9 -3 -4 -2 -3 -3 -1 -3 -1 -1 -3 -3 -3 -3 -1 -1 -1 -2 -2
D -2 -3  6  2 -3 -1 -1 -3 -1 -4 -3  1 -1  0 -2  0 -1 -3 -4 -3
E -1 -4  2  5 -3 -2  0 -3  1 -3 -2  0 -1  2  0  0 -1 -2 -3 -2
F -2 -2 -3 -3  6 -3 -1  0 -3  0  0 -3 -4 -3 -3 -2 -2 -1  1  3
G  0 -3 -1 -2 -3  6 -2 -4 -2 -4 -3  0 -2 -2 -2  0 -2 -3 -2 -3
H -2 -3 -1  0 -1 -2  8 -3 -1 -3 -2  1 -2  0  0 -1 -2 -3 -2  2
I -1 -1 -3 -3  0 -4 -3  4 -3  2  1 -3 -3 -3 -3 -2 -1  3 -3 -1
K -1 -3 -1  1 -3 -2 -1 -3  5 -2 -1  0 -1  1  2  0 -1 -2 -3 -2
L -1 -1 -4 -3  0 -4 -3  2 -2  4  2 -3 -3 -2 -2 -2 -1  1 -2 -1
M -1 -1 -3 -2  0 -3 -2  1 -1  2  5 -2 -2  0 -1 -1 -1  1 -1 -1
N -2 -3  1  0 -3  0  1 -3  0 -3 -2  6 -2  0  0  1  0 -3 -4 -2
P -1 -3 -1 -1 -4 -2 -2 -3 -1 -3 -2 -2  7 -1 -2 -1 -1 -2 -4 -3
Q -1 -3  0  2 -3 -2  0 -3  1 -2  0  0 -1  5  1  0 -1 -2 -2 -1
R -1 -3 -2  0 -3 -2  0 -3  2 -2 -1  0 -2  1  5 -1 -1 -3 -3 -2
S  1 -1  0  0 -2  0 -1 -2  0 -2 -1  1 -1  0 -1  4  1 -2 -3 -2
T  0 -1 -1 -1 -2 -2 -2 -1 -1 -1 -1  0 -1 -1 -1  1  5  0 -2 -2
V  0 -1 -3 -2 -1 -3 -3  3 -2  1  1 -3 -2 -2 -3 -2  0  4 -3 -1
W -3 -2 -4 -3  1 -2 -2 -3 -3 -2 -1 -4 -4 -2 -3 -3 -2 -3 11  2
Y -2 -2 -3 -2  3 -3  2 -1 -2 -1 -1 -2 -3 -1 -2 -2 -2 -1  2  7
"""


def _blosum62() -> dict:
    table = {}
    for line in _BLOSUM62_ROWS.strip().splitlines():
        parts = line.split()
        row = parts[0]
        for col, value in zip(AA20, parts[1:]):
            table[(row, col)] = int(value)
    return table


BLOSUM62 = _blosum62()


# ==========================================================================
# 1. The 20 side chains as a two-axis design space — module 01
# ==========================================================================


def fig_side_chain_space() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    # D/N and E/Q share a hydropathy of -3.5 and nearly share a volume, so
    # their markers are nudged sideways (drawing only; the caption says so).
    nudge = {"D": 0.30, "N": -0.30, "E": 0.30, "Q": -0.30}
    for letter in AA20:
        cls = AA_CLASS[letter]
        x = KD_HYDROPATHY[letter] + nudge.get(letter, 0.0)
        ax.scatter(
            x, AA_VOLUME[letter], s=340, zorder=3,
            facecolor=CLASS_COLOR[cls], edgecolor="white", linewidth=1.4,
        )
        ax.text(
            x, AA_VOLUME[letter], letter, ha="center",
            va="center", color="white", fontsize=11, fontweight="bold",
            zorder=4,
        )

    ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    ax.text(0.25, 240, "greasy →", color=AMBER, fontsize=10, ha="left")
    ax.text(-0.25, 240, "← water-loving", color=TEAL, fontsize=10, ha="right")

    for letter, dx, dy, text in [
        ("G", 0.35, -13, "smallest: its side chain is one H"),
        ("P", -1.15, -17, "ring locks the backbone"),
        ("C", 0.9, -17, "makes disulfides"),
        ("W", -1.25, -3, "biggest"),
    ]:
        ax.annotate(
            text, (KD_HYDROPATHY[letter], AA_VOLUME[letter]),
            xytext=(KD_HYDROPATHY[letter] + dx, AA_VOLUME[letter] + dy),
            fontsize=9, color=MUTED, ha="center",
        )

    ax.set_xlabel("Kyte–Doolittle hydropathy  (positive = hydrophobic)")
    ax.set_ylabel("residue volume  (Å$^3$)")
    ax.set_title("The whole alphabet, on two axes")
    ax.set_xlim(-5.6, 5.6)
    ax.set_ylim(40, 255)

    handles = [
        mpatches.Patch(facecolor=CLASS_COLOR[k], edgecolor="white", label=k)
        for k in ["hydrophobic", "polar", "positive", "negative", "special"]
    ]
    # The legend lives in the right panel's empty lower-left corner: both
    # panels use the same class colours, and the scatter has no free corner.

    order = sorted(AA20, key=lambda c: -KD_HYDROPATHY[c])
    values = [KD_HYDROPATHY[c] for c in order]
    colors = [CLASS_COLOR[AA_CLASS[c]] for c in order]
    bx.bar(range(20), values, color=colors, edgecolor="white", linewidth=0.8)
    bx.set_xticks(range(20))
    bx.set_xticklabels(order)
    bx.axhline(0, color=MUTED, linewidth=1.0)
    bx.set_ylabel("hydropathy")
    bx.set_title("Sorted: the core-seeking half and the surface-seeking half")
    bx.text(
        7.0, 2.4, "buried in the core", color=AMBER, fontsize=10,
        fontweight="bold",
    )
    bx.text(
        6.7, -2.75, "out on the surface", color=TEAL, fontsize=10,
        fontweight="bold",
    )
    bx.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.95,
              title="class (both panels)", title_fontsize=9)
    bx.set_ylim(-5.4, 5.2)

    _finish(
        fig, "01-side-chain-space.svg",
        "Left: every standard residue placed by Kyte–Doolittle hydropathy (1982) against mean residue volume\n"
        "(Zamyatnin 1972; backbone included), coloured by the module's five classes; D/N and E/Q, which tie on\n"
        "hydropathy, are nudged apart. Right: the same hydropathy values sorted.\n"
        "The split at zero is the whole hydrophobic-core rule — it is one number per letter, and nothing else.",
    )


# ==========================================================================
# 2. Ramachandran, computed from hard-sphere sterics — module 02
#
# Not a redrawn plot: the allowed region below is found by building an
# alanine dipeptide at each (phi, psi) from standard bond geometry and
# rejecting any conformation where two atoms more than three bonds apart
# overlap. That is exactly Ramachandran's 1963 argument, and it is worth
# seeing that it really does produce the two basins the module names.
# ==========================================================================

# Standard peptide geometry (Engh & Huber refinement targets).
_BOND = {"N-CA": 1.458, "CA-C": 1.525, "C-N": 1.329, "C-O": 1.231,
         "CA-CB": 1.530, "N-H": 1.01}
_ANGLE = {"N-CA-C": 111.2, "CA-C-N": 116.2, "C-N-CA": 121.7,
          "CA-C-O": 120.5, "N-CA-CB": 110.5, "C-N-H": 119.0,
          "N-C-O": 123.0, "N-C-CA": 116.2, "C-N-CA-CB": 122.6}

# Ramachandran's own contact-distance table (1963), in angstrom: the distance
# below which two non-bonded atoms are taken to clash. Two sets — the
# "normally allowed" limit and the "outer limit" a strained residue can reach.
_CONTACT_NORMAL = {
    frozenset("CC"): 3.20, frozenset("CN"): 3.10, frozenset("CO"): 3.00,
    frozenset("NN"): 2.90, frozenset("NO"): 2.90, frozenset("OO"): 2.80,
    frozenset("CH"): 2.40, frozenset("NH"): 2.40, frozenset("OH"): 2.40,
    frozenset("HH"): 2.00,
}
_CONTACT_OUTER = {
    frozenset("CC"): 3.00, frozenset("CN"): 2.90, frozenset("CO"): 2.80,
    frozenset("NN"): 2.70, frozenset("NO"): 2.70, frozenset("OO"): 2.70,
    frozenset("CH"): 2.20, frozenset("NH"): 2.20, frozenset("OH"): 2.20,
    frozenset("HH"): 1.90,
}

# The covalent skeleton of Ace-Ala-Nme, used to find which pairs are close
# enough along the bonds that their distance is fixed by bond angles alone.
_SKELETON = [
    ("CA_prev", "C_prev"), ("C_prev", "O_prev"), ("C_prev", "N"),
    ("N", "H_N"), ("N", "CA"), ("CA", "CB"), ("CA", "C"),
    ("C", "O"), ("C", "N_next"), ("N_next", "CA_next"),
]


def _bond_separation() -> dict:
    """Shortest path in bonds between every pair of atoms, by BFS."""
    adjacency: dict = {}
    for a, b in _SKELETON:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    distance = {}
    for start in adjacency:
        seen = {start: 0}
        queue = [start]
        while queue:
            node = queue.pop(0)
            for neighbour in adjacency[node]:
                if neighbour not in seen:
                    seen[neighbour] = seen[node] + 1
                    queue.append(neighbour)
        for other, steps in seen.items():
            distance[(start, other)] = steps
    return distance


_SEPARATION = _bond_separation()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond: float,
           angle_deg, torsion_deg) -> np.ndarray:
    """Natural-extension-reference-frame placement of a fourth atom.

    Positions are (..., 3) arrays and the angles broadcast against them, so
    the whole (φ, ψ) plane can be built in one call rather than one point at
    a time — the Ramachandran map is a hundred thousand of these.
    """
    angle = np.radians(np.asarray(angle_deg, dtype=float))
    torsion = np.radians(np.asarray(torsion_deg, dtype=float))
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d0 = (-bond * np.cos(angle))[..., None]
    d1 = (bond * np.sin(angle) * np.cos(torsion))[..., None]
    d2 = (bond * np.sin(angle) * np.sin(torsion))[..., None]
    return c + d0 * bc + d1 * m + d2 * n


def _dipeptide(phi, psi, *, glycine: bool = False, tau: float | None = None) -> list:
    """Atoms of Ace-Ala-Nme (or Ace-Gly-Nme) at the given backbone torsions.

    Returns a list of (name, element, xyz). The central residue's N, CA and C
    are placed first; everything else hangs off them, so only φ, ψ and the
    backbone angle τ = ∠N–Cα–C move anything. φ and ψ may be arrays, in
    which case the coordinates that depend on them come back with the same
    leading shape and the ones that do not stay a single point.
    """
    phi, psi = np.asarray(phi, dtype=float), np.asarray(psi, dtype=float)
    n = np.array([0.0, 0.0, 0.0])
    ca = np.array([_BOND["N-CA"], 0.0, 0.0])
    seed = np.array([0.0, 1.0, 0.0])
    c = _place(seed, n, ca, _BOND["CA-C"],
               _ANGLE["N-CA-C"] if tau is None else tau, 0.0)

    # φ is the C_prev–N–CA–C torsion, so C_prev is what φ places.
    c_prev = _place(c, ca, n, _BOND["C-N"], _ANGLE["C-N-CA"], phi)
    # ψ is N–CA–C–N_next.
    n_next = _place(n, ca, c, _BOND["C-N"], _ANGLE["CA-C-N"], psi)
    o = _place(n, ca, c, _BOND["C-O"], _ANGLE["CA-C-O"], psi + 180.0)
    # Both peptide units are planar and trans.
    ca_prev = _place(ca, n, c_prev, _BOND["CA-C"], _ANGLE["N-C-CA"], 180.0)
    o_prev = _place(ca, n, c_prev, _BOND["C-O"], _ANGLE["N-C-O"], 0.0)
    h_n = _place(ca_prev, c_prev, n, _BOND["N-H"], _ANGLE["C-N-H"], 0.0)
    ca_next = _place(ca, c, n_next, _BOND["N-CA"], _ANGLE["C-N-CA"], 180.0)

    atoms = [
        ("CA_prev", "C", ca_prev), ("C_prev", "C", c_prev),
        ("O_prev", "O", o_prev), ("N", "N", n), ("H_N", "H", h_n),
        ("CA", "C", ca), ("C", "C", c), ("O", "O", o),
        ("N_next", "N", n_next), ("CA_next", "C", ca_next),
    ]
    if not glycine:
        # Cβ completes the tetrahedron at Cα. Bisect the N–Cα–C angle, step
        # away from it, and tilt out of the N/Cα/C plane by the amount that
        # makes ∠N–Cα–Cβ come out at 110.5°. The sign of the out-of-plane
        # term is the L/D choice, and L is the one that puts the right-handed
        # α-helix inside the allowed region.
        toward = n - ca
        toward /= np.linalg.norm(toward)
        forward = c - ca
        forward /= np.linalg.norm(forward)
        bisector = toward + forward
        bisector /= np.linalg.norm(bisector)
        normal = np.cross(toward, forward)
        normal /= np.linalg.norm(normal)
        tilt = math.acos(
            -math.cos(math.radians(_ANGLE["N-CA-CB"]))
            / float(np.dot(bisector, toward))
        )
        cb = ca + _BOND["CA-CB"] * (
            -bisector * math.cos(tilt) + normal * math.sin(tilt)
        )
        atoms.append(("CB", "C", cb))
    return atoms


def _mobile_pairs(glycine: bool) -> list:
    """Indices of the atom pairs whose distance φ and ψ actually change.

    Everything else in the dipeptide is rigid: the two peptide units are
    planar and ω is fixed at 180°, so most pairs sit at a distance set by
    bond angles alone and would only add a constant offset to every point on
    the map. Rather than reason about which those are, measure it — sample
    the pair distance across the whole (φ, ψ) plane and keep the pairs that
    move by more than a hundredth of an angstrom.
    """
    samples = [(float(p), float(s)) for p in range(-180, 180, 45)
               for s in range(-180, 180, 45)]
    geometries = [_dipeptide(p, s, glycine=glycine) for p, s in samples]
    count = len(geometries[0])
    mobile = []
    for i in range(count):
        for j in range(i + 1, count):
            if _SEPARATION.get((geometries[0][i][0], geometries[0][j][0]), 99) <= 2:
                continue
            spread = [
                float(np.linalg.norm(g[i][2] - g[j][2])) for g in geometries
            ]
            if max(spread) - min(spread) > 0.01:
                mobile.append((i, j))
    return mobile


_MOBILE = {False: _mobile_pairs(False), True: _mobile_pairs(True)}


#: τ = ∠N–Cα–C is not rigid. Opening it by a couple of degrees costs very
#: little energy and relieves a lot of strain, which is exactly why the
#: α-helix — which sits right on the boundary at the textbook τ of 111.2° —
#: is in fact comfortable. Each grid point below takes the best τ available.
_TAU_RANGE = (108.5, 111.2, 114.0)


def _worst_clash(phi, psi, table: dict, *, glycine: bool = False):
    """Worst overlap in angstrom against `table`. Negative means no clash.

    Minimised over the small range of backbone angles τ a real residue can
    reach, so the map answers "can this conformation exist?" rather than
    "does it exist at one idealised bond angle?". φ and ψ may be arrays.
    """
    phi, psi = np.asarray(phi, dtype=float), np.asarray(psi, dtype=float)
    best = np.full(np.broadcast(phi, psi).shape, 9.9)
    for tau in _TAU_RANGE:
        atoms = _dipeptide(phi, psi, glycine=glycine, tau=tau)
        worst = np.full_like(best, -9.9)
        for i, j in _MOBILE[glycine]:
            contact = table[frozenset(atoms[i][1] + atoms[j][1])]
            gap = contact - np.linalg.norm(atoms[i][2] - atoms[j][2], axis=-1)
            worst = np.maximum(worst, gap)
        best = np.minimum(best, worst)
    return best if best.ndim else float(best)


def fig_ramachandran() -> None:
    grid = np.arange(-180, 181, 1.0)
    phi_grid, psi_grid = np.meshgrid(grid, grid)
    general = _worst_clash(phi_grid, psi_grid, _CONTACT_OUTER)
    glycine = _worst_clash(phi_grid, psi_grid, _CONTACT_OUTER, glycine=True)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 5.2))

    ax.contourf(grid, grid, glycine, levels=[-9.9, 0.0], colors=["#ede9fe"])
    ax.contourf(grid, grid, general, levels=[-9.9, 0.0], colors=["#93c5fd"])
    ax.contour(grid, grid, general, levels=[0.0], colors=[BLUE], linewidths=1.3)
    ax.contour(grid, grid, glycine, levels=[0.0], colors=[VIOLET],
               linewidths=1.1, linestyles="dashed")

    # The canonical left-handed helix (+57, +47) sits a few hundredths of an
    # angstrom past the outer limit for alanine but inside glycine's region,
    # which is why the residues found there are mostly Gly. The label says so,
    # with the overlap computed rather than asserted.
    left_overlap = _worst_clash(57.0, 47.0, _CONTACT_OUTER)
    left_label = (f"left-handed helix\n{left_overlap:.2f} Å clash for Ala,\n"
                  "open to Gly" if left_overlap > 0 else "left-handed helix")
    for phi, psi, name, color, dx, dy in [
        (-57, -47, "α-helix", RED, 62, -22),
        (-139, 135, "β-sheet", GREEN, -8, -42),
        (-79, 149, "polyproline II", ORANGE, 70, 2),
        (57, 47, left_label, PINK, 62, 62),
    ]:
        ax.scatter([phi], [psi], s=80, color=color, zorder=6,
                   edgecolor="white", linewidth=1.2)
        ax.annotate(
            name, (phi, psi), xytext=(phi + dx, psi + dy), color=color,
            fontsize=9.5, fontweight="bold", ha="center", zorder=7,
            arrowprops=dict(arrowstyle="-", color=color, linewidth=0.9),
        )

    ax.set_xlabel("φ  (degrees)")
    ax.set_ylabel("ψ  (degrees)")
    ax.set_title("Ramachandran, from hard spheres alone")
    ax.set_xticks(range(-180, 181, 90))
    ax.set_yticks(range(-180, 181, 90))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_aspect("equal")
    ax.grid(False)

    share = float((general <= 0).mean())
    gly_share = float((glycine <= 0).mean())
    ax.text(
        172, -172, f"a general residue reaches {share:.0%} of the plane\n"
        f"glycine, with no Cβ, reaches {gly_share:.0%} (dashed)",
        ha="right", va="bottom", fontsize=9.5, color=MUTED,
        bbox=dict(facecolor=BG, edgecolor=GRID, boxstyle="round,pad=0.4"),
    )

    # Right panel: the helical wheel. 100 degrees per residue is why the
    # hydrophobic face of an amphipathic helix has period 3.6.
    twist = 100.0
    count = 18
    angles = np.radians(np.arange(count) * twist)
    bx.add_patch(plt.Circle((0, 0), 1.0, facecolor="none", edgecolor=GRID,
                            linewidth=1.2))
    highlight = {0, 3, 4, 7, 11, 14}
    for i, angle in enumerate(angles):
        x, y = math.sin(angle), math.cos(angle)
        inside = i in highlight
        bx.plot([0.0, x], [0.0, y], color=GRID, linewidth=0.8, zorder=1)
        bx.scatter([x], [y], s=330, zorder=3,
                   facecolor=AMBER if inside else "white",
                   edgecolor=AMBER if inside else MUTED, linewidth=1.3)
        bx.text(x, y, str(i + 1), ha="center", va="center", zorder=4,
                fontsize=9.5, fontweight="bold" if inside else "normal",
                color="white" if inside else MUTED)
    # Positions are placed clockwise from the top as (sin θ, cos θ), so the
    # shaded face is centred on 90° in the wedge's own convention.
    wedge = mpatches.Wedge((0, 0), 1.22, 28, 152, width=1.22,
                           facecolor=AMBER, alpha=0.13, zorder=0)
    bx.add_patch(wedge)
    bx.text(0, -1.42, "100° per residue → 3.6 residues per turn",
            ha="center", fontsize=10, color=INK)
    bx.text(
        1.34, 0.72,
        "Positions 1, 4, 5, 8, 12, 15\nland on one face. That 3–4\nspacing is the signature of an\n"
        "amphipathic helix: greasy side\nin, polar side out.",
        fontsize=9.5, color=MUTED, va="top", ha="left",
    )
    bx.set_xlim(-1.45, 3.3)
    bx.set_ylim(-1.6, 1.45)
    bx.set_aspect("equal")
    bx.axis("off")
    bx.set_title("The helical wheel, looking down the axis", loc="left")

    _finish(
        fig, "02-ramachandran.svg",
        "Left: computed, not copied. At every (φ, ψ) on a 1° grid an Ala dipeptide is built from standard bond\n"
        "geometry and scored against Ramachandran's outer-limit contact distances (1963). Blue is allowed for a\n"
        "residue with a Cβ; pale violet, inside the dashed line, is reachable only by glycine. Right: the 100° twist alone.",
    )


# ==========================================================================
# 3. The folding funnel and the free-energy budget — module 03
# ==========================================================================


def fig_folding_funnel() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    rng = np.random.default_rng(3)
    q = np.linspace(0.0, 1.0, 400)

    # Width of the funnel is conformational entropy: the number of states
    # collapses as native contacts form, and it collapses fastest at the end.
    width = (1.0 - q**1.15) ** 0.62
    energy = -11.0 * q**1.15

    ax.fill_betweenx(energy, -width, width, color="#cfe3fb", zorder=1)
    for _ in range(16):
        offset = rng.uniform(-0.92, 0.92)
        wander = np.cumsum(rng.normal(0, 0.012, q.size))
        wander -= np.linspace(0, wander[-1], q.size)
        # Keep every trajectory inside the funnel it is meant to run down.
        path = np.clip((offset + wander) * width, -0.97 * width, 0.97 * width)
        rugged = (
            0.30 * np.sin(rng.uniform(9, 23) * q + rng.uniform(0, 6))
            + 0.14 * np.sin(rng.uniform(30, 50) * q)
        ) * (1 - q) ** 1.6
        ax.plot(path, energy + rugged, color="#1d4ed8", linewidth=0.7,
                alpha=0.38, zorder=2)
    ax.plot(np.zeros_like(q), energy, color=VIOLET, linewidth=2.2, zorder=4)

    ax.scatter([0], [energy[-1]], s=110, color=VIOLET, zorder=6,
               edgecolor="white", linewidth=1.4)
    ax.text(0.06, energy[-1] + 0.15, "native state", color=VIOLET,
            fontsize=10, fontweight="bold", va="bottom")
    ax.text(0, 0.9, "unfolded ensemble\n(astronomically many states)",
            ha="center", fontsize=10, color=MUTED)
    ax.annotate(
        "", xy=(-1.02, -9.5), xytext=(-1.02, -0.5),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.1),
    )
    ax.text(-1.06, -5.0, "entropy lost", rotation=90, ha="right",
            va="center", fontsize=9.5, color=MUTED)

    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-12.5, 2.4)
    ax.set_xticks([])
    ax.set_ylabel("free energy  (kcal/mol, relative to unfolded)")
    ax.set_title("The funnel: width is entropy, depth is energy")
    ax.grid(False)

    # Right: the budget. Large opposing terms, small difference. The
    # magnitudes are the midpoints of the ranges theory.md tabulates for a
    # ~100-residue globular protein.
    terms = ["hydrophobic\nburial", "H-bonds, vdW,\nelectrostatics",
             "chain\nentropy", "net ΔG"]
    values = [-75.0, -20.0, 85.0, -10.0]
    colors = [AMBER, BLUE, RED, VIOLET]
    bars = bx.bar(terms, values, color=colors, edgecolor="white", linewidth=1.0)
    bx.axhline(0, color=MUTED, linewidth=1.1)
    for bar, value in zip(bars, values):
        bx.text(
            bar.get_x() + bar.get_width() / 2,
            value + (4 if value > 0 else -4),
            f"{value:+.0f}", ha="center",
            va="bottom" if value > 0 else "top", fontsize=10.5,
            fontweight="bold", color=INK,
        )
    bx.set_ylabel("contribution to ΔG  (kcal/mol)")
    bx.set_title("A 100-residue protein's budget", loc="left")
    bx.set_ylim(-100, 175)
    bx.text(
        -0.45, 168,
        "Three big numbers, one small answer. The fold survives on the difference\n"
        "between quantities ten times its size — two or three hydrogen bonds'\n"
        "worth of stability, total. That is why one bad mutation can undo it.",
        fontsize=9.5, color=MUTED, ha="left", va="top",
    )

    _finish(
        fig, "03-folding-funnel.svg",
        "Left: the funnel from a stated model, not a measurement — width is the conformational entropy\n"
        "(1 − Q^1.15)^0.62 and depth the energy −11 Q^1.15 in native-contact fraction Q, with ruggedness added\n"
        "and 16 seeded trajectories run down it. Right: the magnitudes theory.md tabulates for a 100-residue domain.",
    )


# ==========================================================================
# 4. Levinthal's arithmetic — module 04
# ==========================================================================


def fig_levinthal() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    n = np.arange(2, 201)
    states = 3.0 ** n
    seconds = states * 1e-13  # one conformation sampled per 0.1 ps

    ax.semilogy(n, seconds, color=BLUE, linewidth=2.2, zorder=4,
                label="exhaustive search at 0.1 ps per conformation")

    age_of_universe = 4.35e17
    for level, label, color in [
        (1.0, "1 second", GRID),
        (3.15e7, "1 year", GRID),
        (age_of_universe, "age of the universe", RED),
    ]:
        ax.axhline(level, color=color, linewidth=1.2,
                   linestyle=(0, (5, 3)), zorder=2)
        ax.text(203, level, label, va="center", fontsize=9.5,
                color=RED if color == RED else MUTED)

    crossing = n[np.argmax(seconds > age_of_universe)]
    ax.scatter([crossing], [seconds[n.tolist().index(crossing)]], s=90,
               color=RED, zorder=6, edgecolor="white", linewidth=1.2)
    ax.annotate(
        f"a {crossing}-residue peptide already\nexhausts the universe's lifetime",
        (crossing, age_of_universe), xytext=(crossing + 18, 1e8),
        fontsize=9.5, color=RED,
        arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=1.0),
    )

    ax.fill_between(n, 1e-6, 1e1, color="#dcfce7", zorder=1)
    ax.text(150, 3e-3, "where real proteins fold\n(microseconds to seconds)",
            fontsize=9.5, color=GREEN, ha="center")

    ax.set_xlabel("chain length  (residues)")
    ax.set_ylabel("time to search every conformation  (seconds)")
    ax.set_title("Levinthal's arithmetic, at three conformations per residue")
    ax.set_ylim(1e-6, 1e90)
    ax.set_xlim(0, 200)
    ax.set_yticks([10.0 ** k for k in range(-6, 91, 12)])

    # Right: the resolution. A funnel with a modest downhill bias reaches the
    # native state in a number of steps that is linear, not exponential, in N.
    rng = np.random.default_rng(4)
    lengths = np.arange(10, 201, 10)
    biased, blind = [], []
    for length in lengths:
        steps = []
        for _ in range(200):
            correct, count = 0, 0
            while correct < length and count < 400_000:
                # A biased random walk in the number of correct contacts:
                # forming one is favoured 4:1, which is a shallow funnel.
                correct += 1 if rng.random() < 0.8 else -1
                correct = max(correct, 0)
                count += 1
            steps.append(count)
        biased.append(np.mean(steps))
        blind.append(3.0 ** min(length, 60))

    bx.semilogy(lengths, biased, "o-", color=GREEN, linewidth=2.0,
                markersize=5, label="downhill bias (4:1 toward native)")
    bx.semilogy(lengths[:6], blind[:6], "o-", color=RED, linewidth=2.0,
                markersize=5, label="blind search (3$^N$)")
    bx.set_xlabel("chain length  (residues)")
    bx.set_ylabel("mean steps to reach the native state")
    bx.set_title("The paradox dissolves the moment the search is biased")
    bx.legend(loc="upper left", fontsize=9)
    bx.set_ylim(1e1, 1e30)
    bx.text(
        100, 1e20,
        "Levinthal's estimate assumes the chain\nhas no idea which way is downhill.\n"
        "Give it even a weak preference and the\nsame 200-residue chain folds in a\nnumber of steps you can plot linearly.",
        fontsize=9.5, color=MUTED, ha="center", va="center",
    )

    _finish(
        fig, "04-levinthal.svg",
        "Left: 3^N conformations at 0.1 ps each, the exact arithmetic the module sets up. Right: a seeded simulation\n"
        "of the same chain when contact formation is favoured 4:1 — a one-dimensional biased walk, 200 runs per\n"
        "length. The point of the paradox was never the number; it was the assumption that produces it.",
    )


# ==========================================================================
# 5. Needleman-Wunsch on the course's own two fragments — module 06
# ==========================================================================

GAP_OPEN, GAP_EXTEND = -10.0, -1.0  # the same penalties the exercise sets


def _needleman_wunsch(a: str, b: str):
    """Global alignment with affine gaps. Returns (M, traceback path)."""
    rows, cols = len(a) + 1, len(b) + 1
    neg = -1e9
    match = np.full((rows, cols), neg)
    from_a = np.full((rows, cols), neg)  # gap in b, consuming a
    from_b = np.full((rows, cols), neg)  # gap in a, consuming b
    match[0, 0] = 0.0
    for i in range(1, rows):
        from_a[i, 0] = GAP_OPEN + (i - 1) * GAP_EXTEND
    for j in range(1, cols):
        from_b[0, j] = GAP_OPEN + (j - 1) * GAP_EXTEND

    for i in range(1, rows):
        for j in range(1, cols):
            score = BLOSUM62[(a[i - 1], b[j - 1])]
            match[i, j] = score + max(
                match[i - 1, j - 1], from_a[i - 1, j - 1], from_b[i - 1, j - 1]
            )
            from_a[i, j] = max(match[i - 1, j] + GAP_OPEN,
                               from_a[i - 1, j] + GAP_EXTEND)
            from_b[i, j] = max(match[i, j - 1] + GAP_OPEN,
                               from_b[i, j - 1] + GAP_EXTEND)

    best = np.maximum(np.maximum(match, from_a), from_b)
    # Trace back from the corner through whichever layer is winning.
    i, j = rows - 1, cols - 1
    layer = int(np.argmax([match[i, j], from_a[i, j], from_b[i, j]]))
    path, top, bottom = [(i, j)], [], []
    while i > 0 or j > 0:
        if layer == 0:
            top.append(a[i - 1])
            bottom.append(b[j - 1])
            previous = [match[i - 1, j - 1], from_a[i - 1, j - 1],
                        from_b[i - 1, j - 1]]
            i, j = i - 1, j - 1
            layer = int(np.argmax(previous))
        elif layer == 1:
            top.append(a[i - 1])
            bottom.append("-")
            layer = 0 if match[i - 1, j] + GAP_OPEN >= from_a[i - 1, j] + GAP_EXTEND else 1
            i -= 1
        else:
            top.append("-")
            bottom.append(b[j - 1])
            layer = 0 if match[i, j - 1] + GAP_OPEN >= from_b[i, j - 1] + GAP_EXTEND else 2
            j -= 1
        path.append((i, j))
    return best, path[::-1], "".join(top[::-1]), "".join(bottom[::-1])


def fig_alignment_dp() -> None:
    a, b = MB_FRAGMENT, HBB_FRAGMENT
    best, path, top, bottom = _needleman_wunsch(a, b)

    fig = plt.figure(figsize=(12.2, 5.6))
    grid_spec = fig.add_gridspec(
        2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.1],
        wspace=0.34, hspace=0.42,
    )
    ax = fig.add_subplot(grid_spec[:, 0])
    bx = fig.add_subplot(grid_spec[0, 1])
    cx = fig.add_subplot(grid_spec[1, 1])

    shown = np.ma.masked_less(best, -100)
    image = ax.imshow(shown, cmap="Blues", origin="upper", aspect="auto")
    ax.plot([j for _, j in path], [i for i, _ in path], color=RED,
            linewidth=2.0, zorder=3)
    ax.set_xticks(range(1, len(b) + 1))
    ax.set_xticklabels(list(b), fontsize=7.5)
    ax.set_yticks(range(1, len(a) + 1))
    ax.set_yticklabels(list(a), fontsize=7.5)
    ax.set_xlabel("haemoglobin β fragment")
    ax.set_ylabel("myoglobin fragment")
    ax.set_title("One matrix, filled once, read backwards")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02,
                 label="best score reaching this cell")
    ax.text(
        1.0, len(a) - 0.5,
        f"score {best[-1, -1]:.0f}\n{len(path) - 1} steps",
        fontsize=9.5, color=RED, va="bottom",
    )

    # Top right: what the traceback actually produced.
    bx.axis("off")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    marks = "".join(
        "|" if x == y else (
            " " if "-" in (x, y) or BLOSUM62[(x, y)] <= 0 else ":")
        for x, y in zip(top, bottom)
    )
    bx.text(0.0, 1.0, "The alignment that falls out", fontsize=11.5,
            color=INK, va="top")
    # One text element per character at a fixed pitch, so the columns line
    # up whatever font the browser substitutes; the SVG keeps text as text
    # and a named monospace face may not exist on the reader's machine.
    pitch = 1.0 / len(top)
    for row, (text, color) in enumerate([
        (top, INK), (marks, MUTED), (bottom, INK),
    ]):
        for k, char in enumerate(text):
            if char != " ":
                bx.text((k + 0.5) * pitch, 0.70 - 0.15 * row, char,
                        fontsize=8.6, color=color, va="center",
                        ha="center")
    identities = sum(1 for x, y in zip(top, bottom) if x == y)
    bx.text(
        0.0, 0.12,
        f"|  identical ({identities} of {len(top)})        "
        ":  positive BLOSUM62 score",
        fontsize=9, color=MUTED, va="top",
    )

    # Bottom right: why the score matrix, and not a match count, is what
    # makes the alignment biological.
    pairs = [("W", "W"), ("K", "R"), ("L", "I"), ("V", "A"), ("W", "D"),
             ("G", "W")]
    heights = [BLOSUM62[p] for p in pairs]
    bars = cx.bar(
        [f"{x}↔{y}" for x, y in pairs], heights,
        color=[GREEN if h > 0 else (MUTED if h == 0 else RED) for h in heights],
        edgecolor="white", linewidth=0.8,
    )
    for bar, h in zip(bars, heights):
        cx.text(bar.get_x() + bar.get_width() / 2,
                h + (0.5 if h >= 0 else -0.5), f"{h:+d}" if h else "0",
                ha="center", va="bottom" if h >= 0 else "top", fontsize=9,
                color=INK)
    cx.set_ylim(min(heights) - 2.5, max(heights) + 2.5)
    cx.axhline(0, color=MUTED, linewidth=1.0)
    cx.set_ylabel("BLOSUM62", fontsize=9.5)
    cx.tick_params(labelsize=9)
    cx.set_title(
        "Not all swaps are equal: losing a tryptophan\n"
        "costs far more than lysine → arginine",
        fontsize=9.5, color=MUTED, loc="left",
    )

    # tight_layout cannot lay out the colorbar beside a gridspec column, so
    # the margins are set here and the caption band reserved explicitly.
    ax._diagram = True
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.20)

    _finish(
        fig, "06-alignment-dp.svg",
        "The actual Needleman–Wunsch matrix for the two fragments the exercise aligns, with BLOSUM62 scores and\n"
        "affine gaps (open −10, extend −1) — the same settings the exercise uses. Every cell holds the best score\n"
        "of any alignment reaching it; the red line is the traceback. Diagonal runs are aligned pairs, flat runs gaps.",
    )


# ==========================================================================
# 6. Conservation in a real column — module 07
# ==========================================================================


def _column_entropy(column: str) -> float:
    counts = {letter: column.count(letter) for letter in set(column)}
    total = len(column)
    return -sum(
        (c / total) * math.log2(c / total) for c in counts.values() if c
    )


def fig_conservation() -> None:
    columns = ["".join(row[i] for row in MSA) for i in range(len(MSA[0]))]
    # abs() turns the -0.0 a zero-entropy column produces into a printable 0.
    entropy = [abs(_column_entropy(c)) for c in columns]
    ceiling = math.log2(len(MSA))

    fig = plt.figure(figsize=(11.6, 6.0))
    grid_spec = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.30)
    ax = fig.add_subplot(grid_spec[0])
    bx = fig.add_subplot(grid_spec[1])

    # Columns are numbered from 0, exactly as the module 07 exercise prints
    # them ("Col 13 ... W"), so the figure and the learner's output agree.
    # Both panels share one x coordinate per column so bars sit over letters.
    positions = np.arange(len(columns))
    span = (-0.6, len(columns) - 0.4)
    colors = [GREEN if h == 0 else (AMBER if h < 1.0 else RED) for h in entropy]
    ax.bar(positions, entropy, color=colors, edgecolor="white", linewidth=0.8)
    ax.axhline(ceiling, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)))
    ax.text(span[1] - 0.2, ceiling - 0.08,
            f"{ceiling:.2f} bits = all six residues differ",
            fontsize=9, color=MUTED, va="top", ha="right")
    ax.set_xticks(positions)
    ax.set_ylabel("Shannon entropy  (bits)")
    ax.set_xlabel("column index  (from 0, as the exercise prints it)")
    ax.set_title("Six globin fragments: which columns refuse to change")
    ax.set_xlim(*span)
    ax.set_ylim(0, ceiling + 0.3)

    invariant = [i for i, h in enumerate(entropy) if h == 0.0]
    ax.text(
        -0.3, ceiling - 0.08,
        f"{len(invariant)} of {len(columns)} columns are perfectly conserved",
        fontsize=9.5, color=GREEN, va="top",
    )

    # The alignment itself, coloured by whether the residue is the column's
    # consensus, so the eye can find the conserved spine without counting.
    bx.axis("off")
    bx.set_xlim(*span)
    bx.set_ylim(-1.4, len(MSA) - 0.4)
    for row, sequence in enumerate(MSA):
        y = len(MSA) - row - 1
        bx.text(-0.7, y, f"seq{row + 1}", ha="right", va="center",
                fontsize=9, color=MUTED)
        for i, letter in enumerate(sequence):
            consensus = max(set(columns[i]), key=columns[i].count)
            conserved = entropy[i] == 0.0
            bx.add_patch(mpatches.Rectangle(
                (i - 0.45, y - 0.42), 0.9, 0.84, linewidth=0,
                facecolor="#dcfce7" if conserved
                else ("#fef3c7" if letter == consensus else "#fee2e2"),
            ))
            bx.text(i, y, letter, ha="center", va="center", fontsize=9.5,
                    color=INK if letter == consensus else RED,
                    fontweight="bold" if conserved else "normal")
    for i, h in enumerate(entropy):
        bx.text(i, -0.85, f"{h:.2f}", ha="center", va="center",
                fontsize=8, color=MUTED)
    bx.text(-0.7, -0.85, "bits", ha="right", va="center", fontsize=8.5,
            color=MUTED)

    _finish(
        fig, "07-conservation-entropy.svg",
        "Computed from the six-sequence alignment the module's exercise loads, verbatim. Green columns are\n"
        "invariant (zero bits), amber columns vary a little, red columns vary freely. The conserved spine is what\n"
        "a co-evolution method reads, and it is the same quantity the exercise prints one line at a time.",
    )


# ==========================================================================
# 7. Attention as a soft BLOSUM lookup — module 10
# ==========================================================================


def fig_attention_lookup() -> None:
    """Attention is a substitution matrix the model gets to choose.

    The scores below are real BLOSUM62 rows, pushed through the same softmax
    attention uses, so the reader can see that the only difference between a
    hand-written substitution table and an attention head is where the score
    came from and how sharp the softmax is.
    """
    # Isoleucine rather than tryptophan: W scores itself 11, which drowns
    # every other key at any temperature and hides the effect being shown.
    # I's row is graded (I 4, V 3, L 2, M 1, F 0, ...), so the three
    # temperatures visibly differ.
    query = "I"
    keys = list("IVLMFYTKD")
    scores = np.array([float(BLOSUM62[(query, k)]) for k in keys])

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.4, 4.8))

    ax.barh(range(len(keys)), scores,
            color=[GREEN if s > 0 else RED for s in scores],
            edgecolor="white", linewidth=0.8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{k}  ({AA_NAME[k]})" for k in keys])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_xlabel("raw score  $q \\cdot k$")
    ax.set_title(f"Step 1: score query {query} ({AA_NAME[query]})\nagainst every key",
                 fontsize=11)

    for temperature, color, label in [
        (0.5, RED, "τ = 0.5  (sharp)"),
        (1.0, BLUE, "τ = 1  (BLOSUM as written)"),
        (3.0, GREEN, "τ = 3  (blurry)"),
    ]:
        weights = np.exp(scores / temperature)
        weights /= weights.sum()
        bx.plot(range(len(keys)), weights, "o-", color=color, linewidth=1.9,
                markersize=6, label=f"{label}: {weights[0]:.2f} on {query}")
    bx.set_xticks(range(len(keys)))
    bx.set_xticklabels(keys)
    bx.set_ylabel("attention weight")
    bx.set_xlabel("key residue")
    bx.set_title("Step 2: softmax at three temperatures", fontsize=11)
    bx.legend(fontsize=8.5, loc="upper right")
    bx.set_ylim(0, 1.05)

    # The third panel: the same operation applied to every query at once is
    # exactly a 20x20 attention matrix, which is what BLOSUM62 already is.
    matrix = np.array(
        [[float(BLOSUM62[(a, b)]) for b in AA20] for a in AA20]
    )
    weights = np.exp(matrix)
    weights /= weights.sum(axis=1, keepdims=True)
    image = cx.imshow(weights, cmap="Purples", vmin=0, vmax=0.5)
    cx.set_xticks(range(20))
    cx.set_xticklabels(list(AA20), fontsize=8)
    cx.set_yticks(range(20))
    cx.set_yticklabels(list(AA20), fontsize=8)
    cx.set_title("Step 3: all 20 queries at once,\na fixed attention matrix (τ = 1)",
                 fontsize=11)
    cx.grid(False)
    fig.colorbar(image, ax=cx, fraction=0.046, pad=0.02, label="weight")

    _finish(
        fig, "10-attention-lookup.svg",
        "Every number here is a real BLOSUM62 entry pushed through softmax. The point is the shape of the\n"
        "operation, not the table: score a query against every key, normalise, take the weighted average. A\n"
        "transformer's difference is that it learns the scores per context instead of reading them off a card.",
    )


# ==========================================================================
# 8. What masked-language-model training actually does — module 11
# ==========================================================================


def fig_masked_prediction() -> None:
    fig = plt.figure(figsize=(12.4, 5.0))
    grid_spec = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0],
                                 wspace=0.36)
    ax = fig.add_subplot(grid_spec[0])
    bx = fig.add_subplot(grid_spec[1])
    cx = fig.add_subplot(grid_spec[2])

    # Left: the 15% / 80-10-10 recipe, drawn to scale.
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.add_patch(mpatches.Rectangle((2, 72), 96, 14, facecolor=WASH,
                                    edgecolor=MUTED, linewidth=1.0))
    ax.add_patch(mpatches.Rectangle((2, 72), 96 * 0.15, 14,
                                    facecolor="#c7b6ea", edgecolor=VIOLET,
                                    linewidth=1.2))
    ax.text(50, 90, "every training sequence", ha="center", fontsize=10.5,
            color=INK)
    ax.text(2, 68, "15% chosen", ha="left", fontsize=9.5, color=VIOLET,
            va="top")
    ax.text(98, 68, "85% left alone: no loss on these", ha="right",
            fontsize=9.5, color=MUTED, va="top")

    splits = [(0.80, "replaced by <mask>", VIOLET),
              (0.10, "replaced by a random residue", AMBER),
              (0.10, "left unchanged", TEAL)]
    ax.text(13, 55, "of the chosen 15%:", ha="left", fontsize=9.5, color=INK)
    x = 2.0
    for share, label, color in splits:
        width = 96 * share
        ax.add_patch(mpatches.Rectangle((x, 32), width, 14, facecolor=color,
                                        alpha=0.25, edgecolor=color,
                                        linewidth=1.2))
        x += width
    ax.text(2 + 96 * 0.40, 39, "80%", ha="center", va="center",
            fontsize=11, color=VIOLET, fontweight="bold")
    ax.annotate("", xy=(9.2, 47), xytext=(9.2, 64),
                arrowprops=dict(arrowstyle="-|>", color=VIOLET, linewidth=1.2))
    for i, (share, label, color) in enumerate(splits):
        ax.add_patch(mpatches.Rectangle((2, 21 - 9 * i), 4, 4.5,
                                        facecolor=color, alpha=0.25,
                                        edgecolor=color, linewidth=1.0))
        ax.text(8, 23.2 - 9 * i, f"{share:.0%}  {label}", ha="left",
                va="center", fontsize=9.5, color=color)
    ax.set_title("The recipe, drawn to scale", loc="left")
    fig.subplots_adjust(left=0.02, right=0.985, top=0.88, bottom=0.30)
    fig._manual_layout = True

    # Middle and right: a conserved column is easy, a variable one is not.
    # Both distributions are real columns of the module 07 alignment, and the
    # column numbers are the 0-based indices that module's exercise prints.
    columns = ["".join(row[i] for row in MSA) for i in range(len(MSA[0]))]
    for panel, index in [(bx, 13), (cx, 4)]:
        column = columns[index]
        entropy = abs(_column_entropy(column))  # avoids printing "-0.00"
        counts = {letter: column.count(letter) / len(column)
                  for letter in sorted(set(column))}
        panel.bar(list(counts), list(counts.values()), color=VIOLET,
                  edgecolor="white", linewidth=1.0, width=0.62)
        panel.set_ylim(0, 1.1)
        panel.set_ylabel("frequency in the family")
        panel.set_xlabel("residue in this column")
        easy = entropy < 0.5
        panel.set_title(
            f"column {index}: {entropy:.2f} bits\n"
            + ("trivial to refill" if easy else "irreducibly uncertain"),
            loc="left", fontsize=10.5,
            color=GREEN if easy else AMBER,
        )

    _finish(
        fig, "11-masked-prediction.svg",
        "Left: BERT's masking recipe, which ESM-2 inherits, bars at their true proportions. The random and\n"
        "unchanged slices exist so the model cannot learn that only <mask> positions matter: at inference there\n"
        "is no mask anywhere. Middle and right: two real columns of the module 07 alignment, numbered from 0 as\n"
        "its exercise prints them. Perplexity never reaches 1 because the right-hand kind of column exists.",
    )


# ==========================================================================
# 9. What scaling a protein language model actually costs — module 13
# ==========================================================================

# Published ESM-2 configurations (Lin et al. 2023, Science 379:1123).
ESM2 = [
    # name, layers, embedding dim, attention heads, parameters
    ("8M", 6, 320, 20, 7_840_842),
    ("35M", 12, 480, 20, 33_965_642),
    ("150M", 30, 640, 20, 148_796_186),
    ("650M", 33, 1280, 20, 651_765_930),
    ("3B", 36, 2560, 40, 2_841_216_282),
    ("15B", 48, 5120, 40, 14_968_252_602),
]


def fig_esm2_family() -> None:
    names = [row[0] for row in ESM2]
    layers = np.array([row[1] for row in ESM2])
    width = np.array([row[2] for row in ESM2])
    params = np.array([row[4] for row in ESM2], dtype=float)

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.6, 4.4))

    index = np.arange(len(names))
    ax.bar(index - 0.2, layers, 0.4, label="layers", color=BLUE,
           edgecolor="white", linewidth=0.8)
    ax.bar(index + 0.2, width / 100.0, 0.4, label="embedding dim ÷ 100",
           color=VIOLET, edgecolor="white", linewidth=0.8)
    ax.set_xticks(index)
    ax.set_xticklabels(names)
    ax.legend(fontsize=9)
    ax.set_title("Depth grows slowly; width grows fast")
    ax.set_ylabel("count")

    # Weight memory is arithmetic, not a measurement: bytes per parameter
    # times parameters, plus the activation cost of one 1000-residue forward.
    for bytes_each, label, color in [
        (4, "fp32", RED), (2, "bf16", BLUE), (1, "int8", GREEN),
    ]:
        bx.plot(index, params * bytes_each / 1e9, "o-", color=color,
                linewidth=2.0, markersize=6, label=label)
    bx.axhline(24, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
    bx.text(0.0, 30, "a 24 GB desktop card", fontsize=9, color=MUTED)
    bx.set_yscale("log")
    bx.set_xticks(index)
    bx.set_xticklabels(names)
    bx.set_ylabel("weights alone  (GB)")
    bx.set_title("Where each model stops fitting on your desk")
    bx.legend(fontsize=9, loc="lower right")

    # Attention is quadratic in length; the FFN is not. For a protein
    # language model the crossover lands inside the range of real proteins.
    # Per layer, in multiply-accumulates: the scores QK^T and the weighted
    # sum AV cost L^2 d each (2 L^2 d), and the 4d^2 attention projections plus
    # the 8d^2 FFN cost 12 d^2 per residue (12 L d^2). Both counted the same
    # way, so the share is L / (L + 6d); the layer count cancels.
    lengths = np.arange(50, 3001, 10)
    for name, _layers, dim, _heads, _params in ESM2[2:]:
        attention = 2 * lengths ** 2 * dim
        linear = 12 * lengths * dim ** 2
        cx.plot(lengths, attention / (attention + linear),
                linewidth=2.0, label=f"ESM-2 {name}")
    cx.axvline(350, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)))
    cx.text(365, 0.62, "median protein\n≈ 350 residues", fontsize=9,
            color=MUTED)
    cx.set_xlabel("sequence length  (residues)")
    cx.set_ylabel("share of FLOPs spent on attention")
    cx.set_title("Proteins are short, so width dominates")
    cx.legend(fontsize=9)
    cx.set_ylim(0, 1)

    _finish(
        fig, "13-esm2-family.svg",
        "Left: the published ESM-2 configurations. Middle: bytes per parameter times parameter count — arithmetic,\n"
        "not a benchmark. Right: per layer, 2L²d / (2L²d + 12Ld²) = L / (L + 6d), for L residues and width d, from the\n"
        "4d² + 8d² weights per layer theory.md counts (multiply-accumulates in both terms; the layer count cancels).\n"
        "For sequences the length of real proteins, a protein language model is a width problem, not a length one.",
    )


# ==========================================================================
# 10. The Evoformer block — module 15
# ==========================================================================


def fig_evoformer_block() -> None:
    d = Diagram(96, caption_lines=3)

    msa_in = d.box(24, 89, "MSA representation", w=40, h=12, kind="key",
                   sub="m : (S, L, c_m)")
    pair_in = d.box(76, 89, "pair representation", w=40, h=12, kind="alt",
                    sub="z : (L, L, c_z)")

    row = d.box(24, 64, "row-wise attention", w=40, h=15,
                sub="along the sequence,\nbiased by the pair")
    col = d.box(24, 44, "column-wise attention", w=40, h=13,
                sub="across homologues")
    transition = d.box(24, 26, "MSA transition", w=40, h=11,
                       sub="a plain FFN")

    tri_mul = d.box(76, 64, "triangular multiplicative\nupdate ×2", w=40, h=15,
                    sub="outgoing and incoming edges")
    tri_att = d.box(76, 44, "triangular attention ×2", w=40, h=13,
                    sub="around the starting and\nthe ending node")
    pair_ffn = d.box(76, 26, "pair transition", w=40, h=11,
                     sub="a plain FFN")

    d.arrow(msa_in, row)
    d.arrow(row, col)
    d.arrow(col, transition)
    d.arrow(pair_in, tri_mul)
    d.arrow(tri_mul, tri_att)
    d.arrow(tri_att, pair_ffn)

    # The two crossings that make the block more than two parallel stacks.
    d.arrow(pair_in, row, label="pair bias $b_{ij}$", color=VIOLET,
            shift=(6, -2.5))
    opm = d.box(50, 8, "outer product mean", w=38, h=11, kind="warn",
                sub="(S, L, c_m) → (L, L, c_z)")
    d.arrow(transition, opm, color=AMBER)
    d.elbow(opm, pair_in, x=101, color=AMBER)

    d.group([row, col, transition], "MSA side", above=False)
    d.group([tri_mul, tri_att, pair_ffn], "pair side", above=False)

    d.note(1, 5, "48 of these blocks,\nand the whole stack\nruns four times over\n"
                 "— one pass plus\nthree recyclings",
           ha="left", italic=True)

    d.finish(
        "15-evoformer-block.svg",
        "One Evoformer block. The two stacks would be independent were it not for the two coloured arrows: the\n"
        "pair representation biases row attention (violet), and the outer product mean writes MSA statistics back\n"
        "into the pair representation (amber). Module 15 covers the first crossing, module 16 the second.",
    )


# ==========================================================================
# 11. Where the Evoformer's compute goes — modules 15 and 16
# ==========================================================================


def _evoformer_block_flops(length, depth: int = 512) -> dict:
    """FLOPs per Evoformer block, operation by operation (2 FLOPs per MAC).

    Shapes are the AlphaFold2 defaults (supplement, Algorithms 6-15; the
    public config.py): c_m = 256, c_z = 128; MSA attention 8 heads of 32;
    outer product mean c = 32; triangular multiplication c = 128; triangular
    attention 4 heads of 32; both transitions widen by 4. LayerNorms,
    softmaxes and gates' elementwise work are ignored — they are linear in
    the tensor sizes and small next to the matmuls.
    """
    L = np.asarray(length, dtype=float)
    S, c_m, c_z = float(depth), 256.0, 128.0
    proj_m = 5 * c_m * c_m  # q, k, v, gate and output projections, per MSA entry
    proj_z = 5 * c_z * c_z  # the same five, per pair entry
    return {
        # Algorithm 7: projections, a pair bias (c_z -> 8 heads), and the
        # (S, L, L) score and weighted-sum contractions, 8 heads x 32 = 256.
        "row": 2 * (S * L * proj_m + L * L * c_z * 8 + 2 * S * L * L * 256),
        # Algorithm 8: the same projections; scores are (L, S, S).
        "col": 2 * (S * L * proj_m + 2 * L * S * S * 256),
        # Algorithm 9: c_m -> 4 c_m -> c_m.
        "msa_transition": 2 * (S * L * 2 * c_m * 4 * c_m),
        # Algorithm 10: project to 32 channels, sum outer products over S
        # for every (i, j), then project the flattened 32 x 32 to c_z.
        "opm": 2 * (S * L * 2 * c_m * 32 + S * L * L * 32 * 32
                    + L * L * 32 * 32 * c_z),
        # Algorithms 11-14: two multiplicative updates (six c_z x c_z
        # projections and one L^3 c contraction each) and two triangular
        # attentions (five projections, L^3 scores and L^3 weighted sums).
        "triangle": 2 * (2 * (L * L * 6 * c_z * c_z + L ** 3 * c_z)
                         + 2 * (L * L * (proj_z + c_z * 4) + 2 * L ** 3 * c_z)),
        # Algorithm 15: c_z -> 4 c_z -> c_z.
        "pair_transition": 2 * (L * L * 2 * c_z * 4 * c_z),
    }


def fig_evoformer_cost() -> None:
    lengths = np.arange(50, 2001, 10)
    flops = _evoformer_block_flops(lengths)

    terms = [
        ("triangular ops (4)  $O(L^3 c_z)$", flops["triangle"], RED),
        ("outer product mean  $O(S L^2)$", flops["opm"], AMBER),
        ("row attention  $O(S L^2)$", flops["row"], BLUE),
        ("column attention  $O(L S^2)$", flops["col"], GREEN),
        ("MSA transition  $O(S L c_m^2)$", flops["msa_transition"], VIOLET),
        ("pair transition  $O(L^2 c_z^2)$", flops["pair_transition"], TEAL),
    ]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    for label, cost, color in terms:
        ax.loglog(lengths, cost / 1e9, color=color, linewidth=2.0, label=label)
    ax.set_xlabel("sequence length  (residues)")
    ax.set_ylabel("GFLOPs per Evoformer block")
    ax.set_title("Every operation, one block, MSA depth 512")
    ax.legend(fontsize=8.5, loc="upper left")

    others = np.max([c for _, c, _ in terms[1:]], axis=0)
    largest = int(lengths[np.argmax(flops["triangle"] > others)])
    total = sum(cost for _, cost, _ in terms)
    half = int(lengths[np.argmax(flops["triangle"] > 0.5 * total)])
    ax.axvline(largest, color=INK, linewidth=1.0, linestyle=(0, (5, 3)))
    ax.text(largest * 1.06, 3.0, f"~{largest}: triangular ops\nbecome the largest term",
            fontsize=9, color=INK)

    bottom = np.zeros_like(lengths, dtype=float)
    for label, cost, color in terms:
        share = cost / total
        bx.fill_between(lengths, bottom, bottom + share, color=color,
                        alpha=0.85, linewidth=0, label=label.split("  ")[0])
        bottom += share
    bx.set_xlabel("sequence length  (residues)")
    bx.set_ylabel("share of a block's FLOPs")
    bx.set_title("The cubic share grows, slowly, at S = 512")
    bx.set_xlim(50, 2000)
    bx.set_ylim(0, 1)
    # Same colours as the left panel, whose legend names them.
    for x, text in [(largest, f"{largest}: largest\nsingle term"),
                    (half, f"{half}: half\nthe block")]:
        bx.axvline(x, color=INK, linewidth=1.2, linestyle=(0, (5, 3)))
        bx.text(x - 25, 0.04, text, fontsize=9, color="white", ha="right",
                va="bottom", fontweight="bold")

    _finish(
        fig, "15-evoformer-cost.svg",
        "Counted from AlphaFold2's default shapes — S = 512, c_m = 256, c_z = 128, 8 MSA heads and 4 triangle heads of\n"
        "width 32, outer-product channels 32 — at two FLOPs per multiply-accumulate, projections included. Not timed on\n"
        f"hardware. The triangular ops overtake every other term near {largest} residues but pass half the block only near {half:,}.",
    )


# ==========================================================================
# 12. The outer product mean, in shapes — module 16
# ==========================================================================


def fig_outer_product_mean() -> None:
    d = Diagram(58, caption_lines=3)

    m = d.box(17, 50, "MSA rows at column i", w=32, h=11, kind="key",
              sub="$m_{:,i}$ : (S, c)")
    m2 = d.box(17, 30, "MSA rows at column j", w=32, h=11, kind="key",
               sub="$m_{:,j}$ : (S, c)")

    outer = d.box(50, 40, "outer product\nper sequence", w=26, h=13,
                  sub="(S, c, c)")
    mean = d.box(50, 18, "mean over the\nS sequences", w=26, h=12,
                 kind="warn", sub="(c, c)")
    flat = d.box(84, 18, "flatten + project", w=24, h=12, kind="alt",
                 sub="→ $z_{ij}$ : (c_z,)")

    d.arrow(m, outer)
    d.arrow(m2, outer)
    d.arrow(outer, mean)
    d.arrow(mean, flat)

    d.note(
        50, 56,
        "The only place in the Evoformer where MSA statistics become pair features.",
        ha="center", italic=True,
    )
    d.note(
        4, 8,
        "Why an outer product and not a dot product: a dot product would collapse the two columns to one number,\n"
        "and co-evolution lives in which channel at i goes with which channel at j. Why a mean over sequences:\n"
        "the pair tensor has no sequence axis, and averaging is the permutation-invariant way to lose one.",
        ha="left", va="center",
    )

    d.finish(
        "16-outer-product-mean.svg",
        "The operation in shapes. Run for every (i, j) pair, this is what turns an (S, L, c) MSA tensor into an\n"
        "(L, L, c_z) pair tensor — and it is the step that makes the pair representation a co-evolution readout\n"
        "rather than a second copy of the sequence.",
    )


# ==========================================================================
# 13. Four metrics, one perturbation each — module 19
# ==========================================================================


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Superpose `mobile` onto `target` by the optimal rigid motion."""
    a = mobile - mobile.mean(axis=0)
    b = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return (rotation @ a.T).T + target.mean(axis=0)


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def _gdt_ts(model: np.ndarray, native: np.ndarray) -> float:
    """Mean fraction of residues within 1, 2, 4 and 8 angstrom."""
    distance = np.linalg.norm(model - native, axis=1)
    return float(np.mean([(distance < c).mean() for c in (1, 2, 4, 8)]))


def _tm_score(model: np.ndarray, native: np.ndarray) -> float:
    """TM-score with the standard d0, maximised over seed superpositions.

    The published algorithm searches superpositions built from contiguous
    fragments; the same search is done here over fragment lengths and start
    positions, which is enough to land on the published value for cases like
    these.
    """
    length = len(native)
    d0 = max(1.24 * (length - 15) ** (1 / 3) - 1.8, 0.5)
    best = 0.0
    for window in (length, length // 2, length // 4, 8):
        if window < 4:
            continue
        for start in range(0, length - window + 1, max(window // 2, 1)):
            block = slice(start, start + window)
            placed = _kabsch_apply(model, native, block)
            for _ in range(6):
                distance = np.linalg.norm(placed - native, axis=1)
                score = float((1.0 / (1.0 + (distance / d0) ** 2)).mean())
                best = max(best, score)
                keep = distance < max(d0 * 2.0, 3.5)
                if keep.sum() < 4:
                    break
                placed = _kabsch_apply(model, native, keep)
    return best


def _kabsch_apply(model: np.ndarray, native: np.ndarray, subset) -> np.ndarray:
    """Superpose using only `subset`, then move the whole model with it."""
    a, b = model[subset], native[subset]
    a_centre, b_centre = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - a_centre).T @ (b - b_centre))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return (rotation @ (model - a_centre).T).T + b_centre


def _lddt(model: np.ndarray, native: np.ndarray, cutoff: float = 15.0) -> float:
    """Superposition-free local distance difference test."""
    native_d = np.linalg.norm(native[:, None] - native[None, :], axis=-1)
    model_d = np.linalg.norm(model[:, None] - model[None, :], axis=-1)
    sequence_gap = np.abs(np.arange(len(native))[:, None]
                          - np.arange(len(native))[None, :])
    considered = (native_d < cutoff) & (sequence_gap > 0)
    difference = np.abs(native_d - model_d)[considered]
    return float(np.mean([(difference < t).mean()
                          for t in (0.5, 1.0, 2.0, 4.0)]))


def _reference_backbone(length: int = 120) -> np.ndarray:
    """A two-helix bundle with a linker and a floppy tail, in Cα only."""
    points = []
    rise, twist, radius = 1.5, math.radians(100.0), 2.3
    for i in range(48):  # helix one, running up
        points.append([radius * math.cos(i * twist),
                       radius * math.sin(i * twist), i * rise])
    top = points[-1][2]
    for i in range(1, 13):  # linker, arcing over
        angle = math.pi * i / 13
        points.append([8.0 * (1 - math.cos(angle)) - 1.0,
                       3.0 * math.sin(angle), top + 5.0 * math.sin(angle)])
    for i in range(48):  # helix two, running back down alongside the first
        points.append([12.0 + radius * math.cos(i * twist),
                       radius * math.sin(i * twist), top - i * rise])
    while len(points) < length:  # a disordered tail wandering off
        last = points[-1]
        points.append([last[0] + 3.2, last[1] + 1.1, last[2] - 1.4])
    return np.array(points[:length])


def fig_structure_metrics() -> None:
    rng = np.random.default_rng(19)
    native = _reference_backbone()
    length = len(native)

    # (a) every atom about 1 Å wrong: isotropic Gaussian noise with
    # sigma = 1/sqrt(3) per axis gives a root-mean-square 3-D displacement of
    # exactly 1 Å, so the label and the measured RMSD agree.
    jittered = native + rng.normal(0.0, 1.0 / math.sqrt(3.0), native.shape)

    # (b) both halves perfect, hinged 30 degrees apart at the linker
    hinged = native.copy()
    angle = math.radians(30.0)
    pivot = native[54]
    rotation = np.array([  # about y, so the hinge shows in the x–z view
        [math.cos(angle), 0.0, math.sin(angle)],
        [0.0, 1.0, 0.0],
        [-math.sin(angle), 0.0, math.cos(angle)],
    ])
    hinged[54:] = (rotation @ (hinged[54:] - pivot).T).T + pivot

    # (c) the fold exactly right, the last 20 residues flung away
    tail = native.copy()
    tail[100:] = native[100:] + np.linspace(0, 26, 20)[:, None] * np.array(
        [0.6, 0.7, 0.4]
    )

    cases = [
        ("every atom\n~1 Å off", "1 Å noise", jittered, BLUE),
        ("two rigid halves,\n30° hinge", "hinge", hinged, AMBER),
        ("perfect fold,\n20-residue tail loose", "loose tail", tail, RED),
    ]

    fig = plt.figure(figsize=(12.4, 5.0))
    grid_spec = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.6],
                                 height_ratios=[1.0, 1.6], wspace=0.30,
                                 hspace=0.30)

    rows = []
    for index, (label, short, model, color) in enumerate(cases):
        placed = _kabsch(model, native)
        rows.append((
            short,
            _rmsd(placed, native),
            _gdt_ts(placed, native),
            _tm_score(model, native),
            _lddt(model, native),
        ))
        ax = fig.add_subplot(grid_spec[:, index])
        ax.plot(native[:, 0], native[:, 2], color=MUTED, linewidth=3.0,
                alpha=0.5, label="native", zorder=2)
        ax.plot(placed[:, 0], placed[:, 2], color=color, linewidth=1.6,
                label="model", zorder=3)
        ax.set_title(label, fontsize=10.5, color=color, pad=8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if index == 0:
            ax.legend(fontsize=8.5, loc="lower left")

    # RMSD is in angstrom and the other three are fractions of one, so they
    # get their own axes rather than sharing a misleading scale.
    top_ax = fig.add_subplot(grid_spec[0, 3])
    bottom_ax = fig.add_subplot(grid_spec[1, 3])

    labels = [row[0] for row in rows]
    colors = [case[3] for case in cases]

    bars = top_ax.bar(range(3), [row[1] for row in rows], 0.6, color=colors,
                      edgecolor="white", linewidth=0.8)
    for bar, value in zip(bars, [row[1] for row in rows]):
        top_ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4,
                    f"{value:.2f} Å", ha="center", fontsize=9, color=INK)
    top_ax.set_xticks(range(3))
    top_ax.set_xticklabels(labels, fontsize=9)
    for tick, color in zip(top_ax.get_xticklabels(), colors):
        tick.set_color(color)
    top_ax.set_ylabel("RMSD (Å)")
    top_ax.set_ylim(0, max(row[1] for row in rows) * 1.30)
    top_ax.set_title("Same three models, four verdicts", loc="left")

    metrics = ["GDT-TS", "TM-score", "lDDT"]
    index = np.arange(len(metrics))
    bar_width = 0.26
    for offset, row in enumerate(rows):
        values = list(row[2:])
        bars = bottom_ax.bar(index + (offset - 1) * bar_width, values,
                             bar_width, color=colors[offset],
                             edgecolor="white", linewidth=0.8,
                             label=labels[offset])
        for bar, value in zip(bars, values):
            bottom_ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                           f"{value:.2f}", ha="center", fontsize=8.2,
                           color=INK)
    bottom_ax.set_xticks(index)
    bottom_ax.set_xticklabels(metrics)
    bottom_ax.set_ylim(0, 1.12)
    bottom_ax.set_ylabel("0 to 1, higher is better")

    _finish(
        fig, "19-structure-metrics.svg",
        "All four metrics computed here from their definitions on the same synthetic 120-residue backbone — Kabsch\n"
        "superposition for RMSD and GDT-TS, a fragment search for TM-score, no superposition at all for lDDT.\n"
        "Read the third case: a perfect fold with one loose tail is a disaster by RMSD and barely a scratch by lDDT.",
    )


# ==========================================================================
# 14. Why TM-score needs d0 and RMSD does not have it — module 19
# ==========================================================================


def fig_tm_score_d0() -> None:
    lengths = np.arange(20, 1001)
    d0 = np.maximum(1.24 * (lengths - 15) ** (1 / 3) - 1.8, 0.5)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    ax.plot(lengths, d0, color=BLUE, linewidth=2.2)
    for length in (50, 100, 300, 800):
        value = max(1.24 * (length - 15) ** (1 / 3) - 1.8, 0.5)
        ax.scatter([length], [value], s=70, color=VIOLET, zorder=4,
                   edgecolor="white", linewidth=1.1)
        ax.annotate(f"L={length}\n{value:.2f} Å", (length, value),
                    xytext=(length + 30, value - 0.9), fontsize=9,
                    color=VIOLET)
    ax.set_xlabel("chain length  L  (residues)")
    ax.set_ylabel("$d_0$  (Å)")
    ax.set_title("$d_0 = 1.24\\,(L-15)^{1/3} - 1.8$")
    ax.set_ylim(0, 9)

    # The same physical error scores differently by length under RMSD but
    # comparably under TM-score. That is the entire reason d0 exists.
    error = 3.0
    tm = 1.0 / (1.0 + (error / d0) ** 2)
    bx.plot(lengths, tm, color=GREEN, linewidth=2.2,
            label=f"TM-score of a uniform {error:.0f} Å error")
    bx.axhline(0.5, color=RED, linewidth=1.3, linestyle=(0, (5, 3)))
    bx.text(1000, 0.515, "0.5 — the same fold, by convention", ha="right",
            fontsize=9.5, color=RED)
    bx.axhline(0.17, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)))
    bx.text(1000, 0.185, "0.17 — the score of two random structures",
            ha="right", fontsize=9.5, color=MUTED)
    bx.set_xlabel("chain length  L  (residues)")
    bx.set_ylabel("TM-score")
    bx.set_title("A fixed 3 Å error means different things at different sizes")
    bx.legend(fontsize=9, loc="lower right")
    bx.set_ylim(0, 1)
    bx.text(
        60, 0.86,
        "RMSD would report 3.0 Å for every\npoint on this curve. TM-score says\n"
        "a 3 Å error ruins a 40-residue peptide\nand is a good model of a 600-residue\nprotein — which is the truth.",
        fontsize=9.5, color=MUTED, va="top",
    )

    _finish(
        fig, "19-tm-score-d0.svg",
        "Both panels are the published TM-score definition evaluated directly. The normalisation is the whole\n"
        "point of the metric: without d0, any length-independent threshold on RMSD is wrong at one end of the\n"
        "size range or the other, which is why CASP reports GDT-TS and TM-score rather than ångströms.",
    )


# ==========================================================================
# 15. Three ways to score a mutant with a language model — module 20
# ==========================================================================


def fig_scoring_schemes() -> None:
    d = Diagram(62, caption_lines=3)

    d.note(50, 60, "Score a mutant sequence with a masked language model. Three ways, "
                   "in increasing order of cost and quality.", ha="center",
           italic=True)

    wt = d.box(17, 46, "wild-type marginal", w=32, h=12, kind="alt",
               sub="1 forward pass, total")
    wt_note = d.box(17, 26, "feed the wild-type\nsequence and read\n"
                            "log p(mut) − log p(wt)\nat the mutated position",
                    w=32, h=17, kind="ghost")
    d.arrow(wt, wt_note)
    d.note(17, 11, "Fast, and surprisingly\ncompetitive. The model never\n"
                   "sees the mutation it scores.", ha="center")

    masked = d.box(50, 46, "masked marginal", w=32, h=12, kind="key",
                   sub="1 pass per mutated site")
    masked_note = d.box(50, 26, "mask the position first,\n"
                                "then compare the two\n"
                                "letters in that context", w=32, h=17,
                        kind="ghost")
    d.arrow(masked, masked_note)
    d.note(50, 11, "The default in the ESM\npapers. Removes the model's\n"
                   "pull toward what is already there.", ha="center")

    pll = d.box(83, 46, "pseudo-log-likelihood", w=32, h=12, kind="warn",
                sub="L passes per sequence")
    pll_note = d.box(83, 26, "mask every position in\nturn and sum the\n"
                             "log-probabilities", w=32, h=17, kind="ghost")
    d.arrow(pll, pll_note)
    d.note(83, 11, "Scores a whole variant, not\none site. The only option for\n"
                   "multi-mutants and indels.", ha="center")

    d.finish(
        "20-scoring-schemes.svg",
        "The three scoring schemes the module implements, side by side with what each costs. The cost column is\n"
        "the thing to remember: a deep mutational scan of a 300-residue protein is one forward pass under the\n"
        "first scheme and 300 under the third, and the ranking they produce is usually similar but not identical.",
    )


# ==========================================================================
# 16. Inverse folding — module 21
# ==========================================================================


def fig_proteinmpnn() -> None:
    fig = plt.figure(figsize=(11.8, 5.0))
    grid_spec = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.16)
    ax = fig.add_subplot(grid_spec[0])
    bx = fig.add_subplot(grid_spec[1])

    # Left: the k-nearest-neighbour graph ProteinMPNN actually encodes, on a
    # 60-residue helical hairpin cut from the shared reference backbone
    # (residues 24-83: half of each helix and the linker). Neighbours are
    # found in 3-D; the drawing lays the helix axis horizontally, plotting
    # z across and x up, so the panel is wide rather than a thin column.
    rng = np.random.default_rng(21)
    coords = _reference_backbone()[24:84]
    # The released model uses k = 48; 12 is drawn so the edges stay legible
    # while still reaching across the 12 Å between the two helices.
    k = 12
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    backbone = coords[:, [2, 0]]
    for i in range(len(backbone)):
        for j in np.argsort(distances[i])[:k]:
            ax.plot([backbone[i, 0], backbone[j, 0]],
                    [backbone[i, 1], backbone[j, 1]],
                    color=SOFT, linewidth=0.5, alpha=0.55, zorder=1)
    ax.plot(backbone[:, 0], backbone[:, 1], color=MUTED, linewidth=1.6,
            zorder=2, alpha=0.7)
    ax.scatter(backbone[:, 0], backbone[:, 1], s=46, color=BLUE, zorder=3,
               edgecolor="white", linewidth=0.9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("The input is a graph, not a sequence", loc="left")
    low = backbone[:, 1].min()
    ax.set_ylim(low - 16.0, backbone[:, 1].max() + 3.0)
    ax.text(
        0.03, 0.03,
        f"Each residue is joined to its {k} nearest neighbours in\n"
        "space (ProteinMPNN itself uses 48), across the hairpin as\n"
        "well as along it. Edges carry distances, not residue\n"
        "identities, so the encoder cannot read the sequence.",
        transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom",
    )

    # Right: random decoding order is the trick that makes it usable.
    positions = np.arange(1, 25)
    order = rng.permutation(positions)
    bx.bar(positions, order, color=VIOLET, edgecolor="white", linewidth=0.8)
    bx.set_xlabel("residue position along the chain")
    bx.set_ylabel("decoding step  (1 = first)")
    bx.set_title("Decoding order is random, and that is the feature",
                 loc="left")
    bx.text(
        0.5, 0.95,
        "A left-to-right decoder can only condition on what came before it in\n"
        "sequence. Randomising the order means every position is sometimes\n"
        "decoded late — so the same trained model can be asked to fill in any\n"
        "subset of positions with the rest held fixed. That is what turns an\n"
        "inverse-folding model into a design tool.",
        transform=bx.transAxes, fontsize=9.2, color=MUTED, ha="center",
        va="top",
        bbox=dict(facecolor=BG, edgecolor="none", pad=2.0),
    )
    bx.set_ylim(0, 46)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.27)
    fig._manual_layout = True

    _finish(
        fig, "21-proteinmpnn.svg",
        "Left: the k-nearest-neighbour graph built from a synthetic Cα trace, the same construction ProteinMPNN\n"
        "uses on a real backbone. Right: one seeded random decoding order over 24 positions. Both panels are\n"
        "about the same design decision — never let the model assume it already knows the sequence.",
    )


# ==========================================================================
# 17. The lead-optimisation loop — module 22
# ==========================================================================


def fig_lead_optimisation() -> None:
    d = Diagram(94, caption_lines=3)

    corpus = d.box(18, 87, "pretraining corpus", w=32, h=13, kind="inert",
                   sub="hundreds of millions\nof natural sequences")
    base = d.box(18, 64, "base protein LM", w=32, h=11,
                 sub="modules 9–13")
    template = d.box(55, 87, "template sequence", w=32, h=13, kind="inert",
                     sub="the protein you\nstart from")
    evotuned = d.box(55, 64, "evotuned model", w=32, h=12, kind="key",
                     sub="fine-tuned on the family")

    d.arrow(corpus, base)
    d.arrow(template, evotuned)
    d.arrow(base, evotuned)

    logits = d.box(18, 36, "logiter", w=32, h=14, kind="key",
                   sub="per-position distribution\nover the 20 letters")
    predictor = d.box(55, 36, "predictor", w=32, h=14, kind="alt",
                      sub="embeddings →\nassay value")
    masker = d.box(88, 36, "masking model", w=22, h=14,
                   sub="which positions\nto touch")

    d.arrow(evotuned, logits)
    d.arrow(evotuned, predictor)

    generate = d.box(48, 12, "propose the next 96 sequences", w=62, h=13,
                     kind="warn",
                     sub="sample from the logiter, filter with the predictor")
    d.arrow(logits, generate)
    d.arrow(predictor, generate)
    d.arrow(masker, generate)

    lab = d.box(90, 64, "wet lab", w=18, h=12, kind="warn",
                sub="96-well plates")
    d.elbow(generate, lab, x=102)
    d.arrow(lab, predictor, color=AMBER, label="assay data")
    d.arrow(lab, logits, color=AMBER, curve=0.16)

    d.group([logits, predictor, masker, generate], "one round, repeated")
    d.note(
        50, 96,
        "The only arrow carrying ground truth is the one out of the wet lab. "
        "Everything else is a model of it.",
        ha="center", italic=True,
    )

    d.finish(
        "22-lead-optimisation-loop.svg",
        "The campaign as a loop rather than a pipeline. Each round proposes a plate of candidates, measures them,\n"
        "and retrains both the generator and the filter on what came back. The models are cheap and the plate is\n"
        "not, which is why so much of the design effort goes into spending those 96 wells well.",
    )


# ==========================================================================
# 18. Why informed proposals beat random ones — module 22
# ==========================================================================


def fig_campaign_rounds() -> None:
    rng = np.random.default_rng(22)
    rounds, plate, trials = 8, 96, 400

    def campaign(hit_rate: float, gain_scale: float) -> np.ndarray:
        """Best-so-far activity after each round, averaged over trials.

        A stated model, not data: each well is an improvement with
        probability `hit_rate`, with size drawn from an exponential of scale
        `gain_scale`, and the campaign keeps the best variant found so far.
        """
        best = np.zeros((trials, rounds + 1))
        for trial in range(trials):
            current = 1.0
            for round_index in range(1, rounds + 1):
                hits = rng.random(plate) < hit_rate
                gains = rng.exponential(gain_scale, plate) * hits
                current = current * (1.0 + gains.max())
                best[trial, round_index] = current
            best[trial, 0] = 1.0
        return best.mean(axis=0)

    # One gain scale for every campaign in both panels, so the two panels
    # describe the same model and differ only in the hit rate.
    gain_scale = 0.12
    directed = campaign(0.01, gain_scale)
    guided = campaign(0.18, gain_scale)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    x = np.arange(rounds + 1)
    ax.plot(x, directed, "o-", color=MUTED, linewidth=2.2, markersize=6,
            label="random mutagenesis  (1% of wells improve)")
    ax.plot(x, guided, "o-", color=VIOLET, linewidth=2.2, markersize=6,
            label="model-proposed  (18% of wells improve)")
    ax.set_xlabel("round  (one 96-well plate each)")
    ax.set_ylabel("best variant found, × starting activity")
    ax.set_title("The same number of wells, spent differently")
    ax.legend(fontsize=9, loc="upper left")

    target = directed[-1]
    reached = int(np.argmax(guided >= target))
    ax.axhline(target, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)))
    ax.annotate(
        f"the guided campaign passes eight\nrandom rounds in {reached}",
        (reached, target), xytext=(1.2, guided[-1] * 0.62),
        fontsize=9.5, color=VIOLET,
        arrowprops=dict(arrowstyle="-|>", color=VIOLET, linewidth=1.0,
                        connectionstyle="arc3,rad=-0.25"),
    )

    # The second panel is the honest caveat: it is the hit rate that matters,
    # and the hit rate is the thing the model has to earn.
    rates = np.linspace(0.005, 0.35, 70)
    finals = np.array([campaign(r, gain_scale)[-1] for r in rates])
    bx.semilogy(rates * 100, finals, color=BLUE, linewidth=2.2)
    bx.set_xlabel("share of proposed variants that improve  (%)")
    bx.set_ylabel(f"best variant after {rounds} rounds  (log scale)")
    bx.set_title("Everything depends on one number")
    bx.set_yticks([1, 2, 5, 10, 20, 30])
    bx.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "30×"])
    bx.minorticks_off()
    bx.set_ylim(1, 35)

    def at(rate: float) -> float:
        return float(campaign(rate, gain_scale)[-1])

    # The two steps the module's prose compares, measured on the same model.
    for lo, hi, color, dx, dy in [(0.01, 0.05, VIOLET, 1.5, 0.62),
                                  (0.20, 0.35, AMBER, -2.0, 0.66)]:
        a, b = at(lo), at(hi)
        bx.plot([lo * 100, hi * 100], [a, b], "o", color=color, markersize=7,
                zorder=5)
        bx.annotate("", (hi * 100, b), xytext=(lo * 100, a),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    linewidth=1.4))
        bx.text((lo + hi) * 50 + dx, (a * b) ** 0.5 * dy,
                f"{lo:.0%} → {hi:.0%}:  × {b / a:.1f}", color=color,
                fontsize=9.5, ha="left" if lo < 0.1 else "center",
                fontweight="bold")
    bx.text(
        0.97, 0.05,
        "On the multiplicative scale that compounding\n"
        "works in, the curve is steepest at the left: the\n"
        "first points of hit rate buy far more than the last.",
        transform=bx.transAxes, fontsize=9.0, color=MUTED, va="bottom",
        ha="right",
    )

    _finish(
        fig, "22-campaign-rounds.svg",
        "A stated model, not measured data: each of 96 wells improves with some probability, the gain is\n"
        "exponential, the best variant is carried forward, and 400 campaigns are averaged at each setting.\n"
        "Both panels use the same gain scale (0.12). Take away the shape, not the values — compounding on the hit rate,\n"
        "and a curve that is steepest early when read as a multiplier.",
    )


FIGURES = [
    fig_side_chain_space,
    fig_ramachandran,
    fig_folding_funnel,
    fig_levinthal,
    fig_alignment_dp,
    fig_conservation,
    fig_attention_lookup,
    fig_masked_prediction,
    fig_esm2_family,
    fig_evoformer_block,
    fig_evoformer_cost,
    fig_outer_product_mean,
    fig_structure_metrics,
    fig_tm_score_d0,
    fig_scoring_schemes,
    fig_proteinmpnn,
    fig_lead_optimisation,
    fig_campaign_rounds,
]


def main() -> None:
    """Write every figure, or only those named on the command line.

    `uv run tools/course-figures/protein_folding_figures.py fig_levinthal`
    regenerates one figure without touching the others' SVG metadata.
    """
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    unknown = wanted - {f.__name__ for f in FIGURES}
    if unknown:
        raise SystemExit(f"unknown figure(s): {', '.join(sorted(unknown))}")
    for figure in FIGURES:
        if not wanted or figure.__name__ in wanted:
            figure()


if __name__ == "__main__":
    main()
