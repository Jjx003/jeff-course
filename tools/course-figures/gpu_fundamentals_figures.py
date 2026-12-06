#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the figures for the GPU & CUDA Fundamentals course.

Run with:

    uv run tools/course-figures/gpu_fundamentals_figures.py          # every module
    uv run tools/course-figures/gpu_fundamentals_figures.py 05 06    # some modules

Figures are written as SVG into `static/courses/gpu-cuda-fundamentals/`.

This file holds only the shared look (palette, rcParams, the caption band) and
the diagramkit wiring. Each module's figures live in `gpu_figures_<NN>.py`
beside it, which exports `FIGURES = [fn, ...]`. Figures that plot measured GPU
numbers never touch a GPU here: they read JSON that a measurement script wrote
into `gpu_data/`, so anyone can regenerate the artwork, and the numbers in the
pictures are the numbers quoted in the prose.

Sizing. The course page shows an SVG at its natural size unless it is wider
than the text column (about 8 in) or taller than the figure cap (about 6.3 in
in a reading module, 4.7 in beside a code editor). Every figure is therefore
drawn FIG_W = 7.2 in wide, so a point of type in a figure is a point on the
screen, and no text is set smaller than the caption. The caption is wrapped
automatically to the figure's width, and the band that holds it is added
*below* the drawing, so a longer caption never squeezes the plot.

Diagrams are checked mechanically as they are written, and any failure prints
to stdout: a label wider than its own box, a label overlapping another label,
and a caption longer than the band reserved for it.

Set FIG_PREVIEW_DIR to also write PNGs somewhere scratch while iterating.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Segoe UI ships a semibold face; the DejaVu fallback does not, and matplotlib
# says so once per text. The SVG names the weight, so the browser picks it.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "static" / "courses" / "gpu-cuda-fundamentals"
DATA = HERE / "gpu_data"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFTGREY = "#94a3b8"
PALEGREY = "#cbd5e1"
SLATE = "#64748b"
VIOLET = "#4a2b7a"
VIOLET_MID = "#8b74b8"
VIOLET_FILL = "#f2eff8"
TEAL = "#0f766e"
TEAL_FILL = "#ecf5f4"
AMBER = "#b45309"
AMBER_FILL = "#fdf4e7"
RED = "#dc2626"
BLUE = "#2563eb"
GREEN = "#16a34a"

# One colour per concept, across every figure of the course. A reader who has
# learned that amber means "the slow way" in module 6 should not have to learn
# it again in module 12.
LAB = VIOLET        # the kernel this module builds; the figure's subject
MEASURED = VIOLET   # measured points, when a figure compares them with a model
GOOD = TEAL         # the improved variant: tiled, padded, fused, pinned, graph
COSTLY = AMBER      # the variant that pays: naive, unfused, pageable, conflicted
MODEL = INK         # a model's prediction, drawn as a line
REF = SLATE         # reference lines: copy speed, DRAM spec, FP32 peak
REF_BAR = SOFTGREY  # reference bars: cuBLAS, the read-only ceiling
CONTEXT = PALEGREY  # everything else that is only there for comparison

FIG_W = 7.2           # inches; the width of every figure in the course
CAPTION_PT = 10.0
CAPTION_LEAD = 1.42
CAPTION_PAD = 0.12    # inches of margin left of and below the caption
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
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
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

_MEASURE = RendererAgg(10, 10, 72)  # at 72 dpi a pixel is a point


def _text_width_in(s: str, size: float) -> float:
    w, _, _ = _MEASURE.get_text_width_height_descent(
        s, FontProperties(family=FONT, size=size), ismath=False)
    return w / 72.0


def wrap_caption(caption: str, width_in: float) -> str:
    """Re-flow a caption to the figure's width, measuring the real font.

    Line breaks in the source are ignored: the author writes a paragraph and
    the figure decides where it breaks, so the caption always fills the width
    and never runs past it. A no-break space (\\u00a0) keeps a short formula
    such as "4 + 2 + 1" on one line."""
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
    """Height of the strip under the drawing that holds `lines` of caption."""
    return 2 * CAPTION_PAD + 0.06 + lines * CAPTION_PT * CAPTION_LEAD / 72.0


def canvas(xlim, ylim, *, width_in: float = FIG_W, pad_in=(0.0, 0.0, 0.0, 0.0)):
    """A hand-drawn figure in data units with equal aspect, sized so the axes
    fill it exactly: no letterboxing, no dead margins. `pad_in` is extra blank
    space (left, right, bottom, top) in inches around the drawing."""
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
    band = getattr(fig, "_gpu_band_in", None)
    if band is None:
        caption = wrap_caption(caption, w)
        band = caption_band_in(caption.count("\n") + 1)
        total = h + band
        fig.set_size_inches(w, total)
        canvases = [ax for ax in fig.axes if getattr(ax, "_canvas", False)]
        if canvases or getattr(fig, "_gpu_fixed", False):
            # Hand-placed axes keep their size in inches and move up.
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
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


def load_data(name: str):
    """Read one measurement file from gpu_data/ (written by a measurement script)."""
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def label_bars(ax, ys, vals, fmt, *, pad: float, size: float = 10.5, color: str = INK,
               bold: set | None = None) -> None:
    """Write each bar's value just past its end."""
    for i, (y, v) in enumerate(zip(ys, vals)):
        ax.text(v + pad, y, fmt(v), va="center", ha="left", fontsize=size, color=color,
                fontweight="semibold" if bold and i in bold else "normal")


sys.path.insert(0, str(HERE))
import diagramkit  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)

# Two extra box kinds, registered for this course only: a solid accent cell
# (the one element a figure points at) and a solid teal one. diagramkit's own
# kinds are untouched, so other courses draw exactly as before.
diagramkit.KINDS.setdefault("solid", (VIOLET, VIOLET, "#ffffff"))
diagramkit.KINDS.setdefault("solid_alt", (TEAL, TEAL, "#ffffff"))


class Diagram(diagramkit.Diagram):
    """diagramkit's canvas with this course's caption band: wrapped to the
    figure width at CAPTION_PT and sized to the caption actually given, so a
    diagram can never reserve the wrong number of lines."""

    def __init__(self, height: float, *, width_in: float = FIG_W, **_ignored) -> None:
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
        self.fig._gpu_band_in = band
        self.caption_lines = lines
        super().finish(name, caption if draw else "")

    def brace(self, x0: float, x1: float, y: float, label: str, *, below: bool = True,
              color: str = MUTED, scale: float = diagramkit.PT_NOTE) -> None:
        """diagramkit's span marker, in a colour that can carry the point."""
        tick = 1.4 if below else -1.4
        self.ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick],
                     color=color, linewidth=0.9, zorder=1, clip_on=False)
        self._text((x0 + x1) / 2, y + (-2.4 if below else 1.6), label,
                   ha="center", va="top" if below else "bottom",
                   color=color, fontsize=self.pt * scale, zorder=1)


def main(argv: list[str]) -> None:
    wanted = set(argv)
    modules = sorted(p.stem for p in HERE.glob("gpu_figures_*.py"))
    for stem in modules:
        nn = stem.removeprefix("gpu_figures_")
        if wanted and nn not in wanted:
            continue
        mod = importlib.import_module(stem)
        for fn in mod.FIGURES:
            fn()


if __name__ == "__main__":
    main(sys.argv[1:])
