"""Block diagrams for the course figure scripts.

The plots in the course figure modules answer "how does this quantity behave?".
A block diagram answers "what flows where?", which is the question most
systems modules actually raise, and it is the picture the ML literature
reaches for.

The look is deliberately plain: white boxes, one stroke weight, one corner
radius, a single accent used only where the figure's point lives. Colour
carries meaning here or it is not used, because a diagram where every box is a
different colour is a diagram where colour says nothing.

Geometry is on a grid 100 units wide, with y in the same units. Every offset
below is absolute rather than a fraction of the box it sits in: proportional
padding is what makes a set of differently-sized boxes look subtly wrong.

A host script uses the kit like this::

    import diagramkit
    from diagramkit import Diagram

    diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)

The lambda matters: it defers the lookup of the host's ``_finish`` to call
time, so a textbook renderer that swaps that function out still gets used.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.path import Path as _MplPath

# Shared with the course plot palettes, so a diagram and a chart on facing
# pages are drawn in the same ink.
BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"

# Set by the host script to a callable (fig, name, caption) -> None that lays
# out and writes the figure. Deliberately not a default: a kit that silently
# wrote somewhere plausible would be worse than one that fails loudly.
WRITER = None

_RAW_FIGURE = plt.figure  # bound before the textbook renderer patches pyplot

# The textbook renderer sets this False: there, LaTeX draws the caption, so the
# diagram fills its canvas instead of reserving a band for one.
DRAW_CAPTIONS = True

# Fonts are a fraction of canvas width rather than fixed points. A figure drawn
# W inches wide and scaled into the book's 4.9in column lands at (pt * 4.9 / W),
# so tying pt to W is what makes one diagram legible on the course page and on
# a book page without redrawing it.
DIAGRAM_W_IN = 7.2

PAPER = "#ffffff"
RULE = "#334155"  # every box edge and arrow, unless the box is accented
SOFT = "#94a3b8"  # group enclosures, span markers, margin notes
WASH = "#f1f5f9"  # inert fills

# At most three accents in one figure, and only where they mean something.
KINDS = {
    "op": (PAPER, RULE, INK),
    "key": ("#f2eff8", "#4a2b7a", INK),  # the book's accent family
    "alt": ("#ecf5f4", "#0f766e", INK),
    "warn": ("#fdf4e7", "#b45309", INK),
    "inert": (WASH, SOFT, MUTED),
    "ghost": ("none", SOFT, SOFT),
}

# One radius, one stroke, one label rhythm — shared by every diagram.
RADIUS = 1.15
STROKE = 0.9
LABEL_RISE = 1.5  # label lifts this far when a sub-label sits under it
SUB_DROP = 2.6

# Content is laid out in 0..100; the canvas extends a little past that on all
# sides so a group enclosure or an edge label at the boundary has room to sit
# without being clipped.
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

    def _toward(self, other):
        """The edge of self that faces `other` (a Node or an (x, y) point),
        by dominant direction."""
        ox, oy = (other.x, other.y) if isinstance(other, Node) else other
        dx, dy = ox - self.x, oy - self.y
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
        # An absolute band: the caption is a fixed number of lines of 9.5pt
        # type, so reserving a *fraction* would scale it with the drawing.
        self.caption_lines = caption_lines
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
        self._fits: list = []   # (text artist, node) pairs checked by finish()
        self._texts: list = []  # (text artist, owner) — checked for overlap
        self._rects: list = []  # (x0, y0, x1, y1, owner) — box and span outlines
        self._owner = 0

    def _next_owner(self) -> int:
        """A fresh id. Text sharing an owner is never reported against
        itself — a box's label and its sub-label are one object."""
        self._owner += 1
        return self._owner

    def _text(self, *args, owner: int | None = None, **kwargs):
        art = self.ax.text(*args, **kwargs)
        self._texts.append((art, self._next_owner() if owner is None else owner))
        return art

    # -- primitives --------------------------------------------------------

    def box(self, x: float, y: float, label: str, *, w: float = 30.0,
            h: float = 11.0, kind: str = "op", sub: str | None = None,
            z: int = 2) -> Node:
        """A labelled box centred on (x, y). `sub` is a second, smaller line
        under the label: a shape, a count, a cost."""
        fill, edge, ink = KINDS[kind]
        owner = self._next_owner()
        self._rects.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, owner))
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
        # A two-line sub-label needs the pair pushed further apart than a
        # one-line one, or the label and the sub close up and touch.
        extra = 1.3 * (sub.count(chr(10)) if sub else 0)
        self._fits.append((self._text(
            x, y + (LABEL_RISE + extra if sub else 0.0), label,
            ha="center", va="center", color=ink, zorder=z + 1,
            fontsize=self.pt * PT_LABEL, linespacing=1.3, owner=owner,
        ), Node(x, y, w, h)))
        if sub is not None:
            self._fits.append((self._text(
                x, y - SUB_DROP - extra, sub, ha="center", va="center",
                color=SOFT if kind == "ghost" else MUTED, zorder=z + 1,
                fontsize=self.pt * PT_SUB, linespacing=1.25, owner=owner,
            ), Node(x, y, w, h)))
        return Node(x, y, w, h)

    def column(self, x: float, top: float, items, *, gap: float = 6.0,
               w: float = 32.0, h: float = 11.0, arrows: bool = True,
               labels=None) -> list:
        """A vertical chain of boxes with one uniform gap, wired top to bottom.

        `items` is a list of (label, sub, kind) triples — sub and kind may be
        omitted. Even spacing is guaranteed by construction rather than by the
        caller getting every coordinate right."""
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
        """A horizontal chain of boxes with one uniform gap, wired left to
        right. Same contract as `column`."""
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
        """Connect two Nodes. Each hands off from whichever edge faces the
        other, so callers state intent rather than geometry."""
        a = src._toward(dst) if isinstance(src, Node) else src
        b = dst._toward(src) if isinstance(dst, Node) else dst
        self.ax.add_patch(
            mpatches.FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=self.pt * 0.8,
                # `width` scales the stroke so an edge can carry a magnitude —
                # an attention weight, a share of traffic — in its thickness.
                linewidth=STROKE * width, color=color or RULE, zorder=z,
                shrinkA=0.0, shrinkB=0.0,
                linestyle=(0, (4, 2.5)) if dashed else "-",
                connectionstyle=f"arc3,rad={curve}",
            )
        )
        if label:
            mx, my = (a[0] + b[0]) / 2 + shift[0], (a[1] + b[1]) / 2 + shift[1]
            self._text(
                mx, my, label, ha="center", va="center", color=MUTED,
                fontsize=self.pt * PT_EDGE, zorder=z + 1, linespacing=1.25,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def elbow(self, src: Node, dst: Node, *, x: float | None = None,
              y: float | None = None, label: str | None = None,
              color: str | None = None, dashed: bool = False, z: int = 4) -> None:
        """A right-angled connector. `x` routes out sideways to that column and
        back in; `y` routes out vertically to that row and across. Use it to
        take a long link around the outside instead of diagonally through the
        middle of the figure."""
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
            self._text(
                verts[1][0], (verts[1][1] + verts[2][1]) / 2, label,
                ha="center", va="center", color=MUTED, rotation=90,
                fontsize=self.pt * PT_EDGE, zorder=z + 1,
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
            )

    def group(self, nodes, label: str | None = None, *, pad: float = 3.5,
              above: bool = True) -> None:
        """A dashed enclosure around a set of boxes: a stage, a device, a
        repeated block."""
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
            # The rounded patch extends RADIUS past the rect, so the caption
            # has to clear that too or the border runs through the type.
            self._text(
                x0, y1 + RADIUS + 1.6 if above else y0 - RADIUS - 1.6, label,
                ha="left", va="bottom" if above else "top",
                color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1,
            )

    def note(self, x: float, y: float, s: str, *, ha: str = "left",
             va: str = "center", color: str = MUTED, italic: bool = False,
             scale: float = PT_NOTE, z: int = 5) -> None:
        """A margin note. Keep these short and out of the flow — the boxes and
        the edge labels should carry the figure on their own."""
        self._text(
            x, y, s, ha=ha, va=va, color=color, fontsize=self.pt * scale,
            zorder=z, linespacing=1.35, style="italic" if italic else "normal",
        )

    def title(self, s: str) -> None:
        """A short line across the top. Optional — the LaTeX caption carries
        the explanation, so a title should name the figure, not argue."""
        self._text(
            50, self.height - 1.5, s, ha="center", va="top", color=INK,
            fontsize=self.pt * PT_LABEL, zorder=5,
        )

    def brace(self, x0: float, x1: float, y: float, label: str, *,
              below: bool = True) -> None:
        """A span marker under (or over) a run of boxes."""
        tick = 1.4 if below else -1.4
        self.ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick],
                     color=SOFT, linewidth=0.8, zorder=1, clip_on=False)
        self._text((x0 + x1) / 2, y + (-2.4 if below else 1.6), label,
                     ha="center", va="top" if below else "bottom",
                     color=SOFT, fontsize=self.pt * PT_NOTE, zorder=1)

    def span(self, x0: float, x1: float, y: float, *, h: float = 5.0,
             kind: str = "op", label: str | None = None, z: int = 2) -> Node:
        """A bar from x0 to x1 centred on y — one interval on a timeline.

        Square corners rather than the rounded box corner: a schedule reads as
        a set of abutting intervals, and rounding makes neighbours look like
        they have gaps between them when they do not."""
        fill, edge, ink = KINDS[kind]
        owner = self._next_owner()
        self._rects.append((x0, y - h / 2, x1, y + h / 2, owner))
        self.ax.add_patch(
            mpatches.Rectangle(
                (x0, y - h / 2), x1 - x0, h, linewidth=STROKE * 0.8,
                facecolor=fill, edgecolor=edge, zorder=z,
            )
        )
        node = Node((x0 + x1) / 2, y, x1 - x0, h)
        if label:
            self._fits.append((self._text(
                node.x, y, label, ha="center", va="center", color=ink,
                zorder=z + 1, fontsize=self.pt * PT_SUB, owner=owner,
            ), node))
        return node

    def scale(self, x0: float, x1: float, y: float, ticks, *,
              label: str | None = None) -> None:
        """A horizontal axis line with labelled ticks, for timelines.

        `ticks` is a sequence of (x, text) pairs already in canvas units."""
        self.ax.plot([x0, x1], [y, y], color=SOFT, linewidth=0.8, zorder=1)
        for tx, text in ticks:
            self.ax.plot([tx, tx], [y, y - 1.2], color=SOFT, linewidth=0.8,
                         zorder=1)
            self._text(tx, y - 2.0, text, ha="center", va="top", color=MUTED,
                         fontsize=self.pt * PT_EDGE, zorder=1)
        if label:
            self._text((x0 + x1) / 2, y - 5.6, label, ha="center", va="top",
                         color=MUTED, fontsize=self.pt * PT_NOTE, zorder=1)

    def lane(self, y: float, name: str, *, x: float = 14.0) -> None:
        """The row label sitting to the left of a timeline lane."""
        self._text(x, y, name, ha="right", va="center", color=INK,
                     fontsize=self.pt * PT_SUB, zorder=3)

    def overflows(self) -> list:
        """Every in-box label that does not actually fit inside its box.

        Eyeballing a preview does not reliably catch a label overhanging its
        border by a millimetre, and that is the defect readers notice first, so
        the check is mechanical: measure each label against the box it was
        placed in and report anything that does not clear its border with a margin.
        """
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

    def collisions(self, *, slack: float = 0.7) -> list:
        """Every label that lands on top of another label, or on a box it
        does not belong to.

        Overflow catches a label too big for its own box. This catches the
        other half: a margin note that drifts onto a neighbour, a group
        caption sitting under the box above it, a column that grew past the
        space left for the line below. Both are defects a reader sees
        immediately and an author, having placed each piece deliberately,
        tends not to. `slack` is how much two boxes may interpenetrate
        before it counts, so a descender brushing a border is not reported.
        """
        self.fig.canvas.draw()
        inv = self.ax.transData.inverted()
        renderer = self.fig.canvas.get_renderer()
        placed = [
            (art.get_text().replace(chr(10), " / "), owner,
             art.get_window_extent(renderer).transformed(inv))
            for art, owner in self._texts if art.get_text().strip()
        ]

        def clash(bb, x0, y0, x1, y1) -> bool:
            return (min(bb.x1, x1) - max(bb.x0, x0) > slack
                    and min(bb.y1, y1) - max(bb.y0, y0) > slack)

        bad = []
        # Anything past the axes is clipped, or lands in the caption band
        # below — either way the reader sees a broken figure, and neither is
        # visible to an overlap test between things that are on the canvas.
        for text_a, _owner, bb_a in placed:
            if (bb_a.x0 < -MARGIN - slack or bb_a.x1 > 100 + MARGIN + slack
                    or bb_a.y0 < -MARGIN - slack or bb_a.y1 > self.height + MARGIN + slack):
                bad.append((text_a, "the edge of the canvas"))
        for i, (text_a, owner_a, bb_a) in enumerate(placed):
            for text_b, owner_b, bb_b in placed[i + 1:]:
                if owner_a != owner_b and clash(bb_a, bb_b.x0, bb_b.y0, bb_b.x1, bb_b.y1):
                    bad.append((text_a, f"the label {text_b!r}"))
            for x0, y0, x1, y1, owner_r in self._rects:
                if owner_a != owner_r and clash(bb_a, x0, y0, x1, y1):
                    bad.append((text_a, f"a box at ({(x0 + x1) / 2:.0f}, {(y0 + y1) / 2:.0f})"))
        return bad

    def finish(self, name: str, caption: str) -> None:
        # The caption band was reserved before the caption existed, so a
        # caption that outgrew it would be drawn over the bottom of the figure.
        lines = caption.count(chr(10)) + 1
        if lines != self.caption_lines:
            print(f"  ! {name}: caption is {lines} lines but the canvas "
                  f"reserved {self.caption_lines}")
        for text, tw, th, bw, bh in self.overflows():
            print(f"  ! {name}: {text!r} needs {tw:.0f}x{th:.0f} "
                  f"but the box is {bw:.0f}x{bh:.0f}")
        for text, onto in self.collisions():
            print(f"  ! {name}: {text!r} overlaps {onto}")
        WRITER(self.fig, name, caption)
