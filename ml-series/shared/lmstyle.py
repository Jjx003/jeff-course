"""Shared matplotlib style for the Learning Machines series.

Every figure script does:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
    import lmstyle as lm
    lm.setup(accent="1A5276")        # the volume's accent hex (from main.tex)
    fig, ax = lm.figure(width="text") # "text" (4.6in), "wide" (6.4in), "margin" (1.7in)
    ...
    lm.save(fig, __file__, "ch03_gradient_field")   # -> ../ch03_gradient_field.pdf

Look: light, calm, Palatino-matching text, no top/right spines, thin gridless
axes, the series palette. Annotate directly on the plot instead of legends
where possible.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE = "#2E86AB"
CORAL = "#E4572E"
GREEN = "#3BA55C"
PURPLE = "#7768AE"
GOLD = "#E1A729"
GRAY = "#8A8F98"
WARN = "#B9770E"
TEAL = "#1F7A6D"
INK = "#2B2B2B"
ACCENT = "#1A5276"

WIDTHS = {"text": 4.6, "wide": 6.4, "margin": 1.7}

_FONT_DIRS = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre",
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre",
    "/usr/local/texlive/texmf-dist/fonts/opentype/public/tex-gyre",
]


def _register_fonts() -> str:
    for d in _FONT_DIRS:
        p = pathlib.Path(d)
        if p.is_dir():
            for f in p.glob("texgyrepagella-*.otf"):
                font_manager.fontManager.addfont(str(f))
            return "TeX Gyre Pagella"
    return "DejaVu Serif"


def setup(accent: str = "1A5276") -> None:
    """Apply the series style. `accent` is the volume's hex colour (no #)."""
    global ACCENT
    ACCENT = "#" + accent.lstrip("#")
    family = _register_fonts()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [family, "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#777777",
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.grid": False,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "axes.prop_cycle": matplotlib.cycler(color=[ACCENT, CORAL, GREEN, PURPLE, GOLD, GRAY]),
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    })


def figure(width: str | float = "text", aspect: float = 0.62, **kw):
    """Create a figure sized for the page. aspect = height/width."""
    w = WIDTHS.get(width, width) if isinstance(width, str) else width
    return plt.subplots(figsize=(w, w * aspect), **kw)


def cmap(name: str = "accent"):
    """Sequential colormap from near-white to the accent (or 'diverging')."""
    if name == "diverging":
        return LinearSegmentedColormap.from_list("lm_div", [BLUE, "#F7F7F7", CORAL])
    return LinearSegmentedColormap.from_list("lm_seq", ["#F8F9FB", ACCENT])


def annotate(ax, text, xy, xytext, color=INK, **kw):
    """Arrow annotation in the series style."""
    ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=8.5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8,
                                shrinkA=2, shrinkB=3,
                                connectionstyle="arc3,rad=0.15"), **kw)


def save(fig, script_file: str, name: str) -> pathlib.Path:
    """Save as figures/<name>.pdf (one directory above figures/src/)."""
    out = pathlib.Path(script_file).resolve().parent.parent / f"{name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    return out
