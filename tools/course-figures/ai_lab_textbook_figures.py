#!/usr/bin/env python
"""Re-render the AI-lab course figures at textbook proportions.

The course figures are 11.8 inches wide with the explanatory caption drawn
*into* the image. That is right for a browser and wrong for a book: the text
column is 4.9 inches, so a 9.5pt baked caption lands at under 4pt on the page,
and the LaTeX \\caption would duplicate it anyway.

This script imports the course figure module and re-runs it with three
overrides:

  * figures are requested at book width, so type is legible after scaling;
  * base font sizes go up, for the same reason;
  * _finish drops the caption band entirely and writes into the textbook's
    figures/ directory (the caption becomes a LaTeX \\caption instead).

Run it from the repository root with the same interpreter used for the course
figures. Only the figures the book actually includes are rendered.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools" / "course-figures" / "ai_lab_interview_figures.py"
OUT = ROOT / "textbooks" / "ai-lab-interviews" / "figures"

# The book's text column is 4.9in. Rendering at 5.8in and scaling to the column
# leaves type at about 85% of nominal, so 10.5pt here reads as ~8.9pt on the
# page — a touch under the body text, which is what a figure wants.
#
# The course figures put their panels side by side, which is right for a
# 12-inch browser figure and hopeless in a 4.9-inch column: two panels get
# 2.4 inches each and the axis labels collide. So a (1, n) grid is transposed
# to (n, 1) here, giving every panel the full measure. Any width_ratios
# becomes height_ratios to match.
#
# Panels are 3in rather than the 2.45in a browser figure gets per panel, because
# a y-axis label is centred on its axes and does not shrink with them: a label
# like "gradient weight relative to mean-only" is about 2.7in of type, and in a
# shorter panel it overhangs into the neighbour and collides with its label.
#
# A column of panels can also run off the bottom of the page. The text block is
# about 7.2in, and a float has to hold its caption too, so the graphic is capped
# at the height that scales to roughly 7.0in in the column. Four panels hit this;
# three do not.
BOOK_WIDTH_IN = 5.8
BASE_FONT = 10.5
PANEL_HEIGHT_IN = 3.0
MAX_STACK_HEIGHT_IN = 8.3


def _load_course_module():
    # The course module imports diagramkit, its sibling. Loading the course
    # module by path does not put that directory on the import path.
    sys.path.insert(0, str(SOURCE.parent))
    spec = importlib.util.spec_from_file_location("course_figs", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["course_figs"] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    figs = _load_course_module()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 1. Rescale every figure request to the book's measure ----------
    original_subplots = plt.subplots
    original_figure = plt.figure

    def rescale(size):
        if not size:
            return size
        width, height = size
        return (BOOK_WIDTH_IN, height * BOOK_WIDTH_IN / width)

    def subplots(*args, **kwargs):
        rows = args[0] if len(args) > 0 else kwargs.get("nrows", 1)
        cols = args[1] if len(args) > 1 else kwargs.get("ncols", 1)
        if rows == 1 and isinstance(cols, int) and cols > 1:
            # Transpose the row of panels into a column of panels. `axes` stays
            # a 1-D array of the same length, so the figure code that indexes
            # axes[0], axes[1], ... keeps working untouched.
            args = (cols, 1) + tuple(args[2:])
            kwargs.pop("nrows", None)
            kwargs.pop("ncols", None)
            stack = min(PANEL_HEIGHT_IN * cols, MAX_STACK_HEIGHT_IN)
            kwargs["figsize"] = (BOOK_WIDTH_IN, stack)
            grid = dict(kwargs.get("gridspec_kw") or {})
            if "width_ratios" in grid:
                grid["height_ratios"] = grid.pop("width_ratios")
            # No explicit hspace: setting one makes the figure incompatible
            # with tight_layout, which then silently does nothing and lets the
            # y-axis labels collide with the neighbouring panel.
            grid.pop("wspace", None)
            grid.pop("hspace", None)
            kwargs["gridspec_kw"] = grid
            return original_subplots(*args, **kwargs)
        if "figsize" in kwargs:
            kwargs["figsize"] = rescale(kwargs["figsize"])
        return original_subplots(*args, **kwargs)

    def figure(*args, **kwargs):
        if "figsize" in kwargs:
            kwargs["figsize"] = rescale(kwargs["figsize"])
        return original_figure(*args, **kwargs)

    plt.subplots = subplots
    plt.figure = figure
    figs.plt.subplots = subplots
    figs.plt.figure = figure

    # ---- 2. Drop the baked caption; the book uses \caption --------------
    def finish(fig, name, caption):  # noqa: ARG001 — caption deliberately unused
        # A Diagram sizes and places its own axes, and tight_layout cannot lay
        # out an equal-aspect axes drawn entirely in data coordinates.
        if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0))
        path = OUT / name
        fig.savefig(path, format="svg")
        plt.close(fig)
        print(f"wrote {path.relative_to(ROOT)}")

    figs._finish = finish

    # Block diagrams draw their own caption band only when they own the
    # caption. Here LaTeX does, so they should fill the canvas instead.
    figs.diagramkit.DRAW_CAPTIONS = False

    # The course SVGs keep live <text> in "Segoe UI" — right for a browser on
    # Windows. The book is built in a container that has no Segoe UI and falls
    # back to Noto Sans, which is wider, so a label that matplotlib measured as
    # fitting its box overflowed it in the PDF. Emitting glyphs as outlines
    # makes the typeset page identical to what was measured here.
    figs.plt.rcParams["svg.fonttype"] = "path"

    # ---- 3. Bigger type, since the whole figure is about to shrink ------
    figs.plt.rcParams.update(
        {
            "font.size": BASE_FONT,
            "axes.titlesize": BASE_FONT + 1,
            "axes.labelsize": BASE_FONT,
            "xtick.labelsize": BASE_FONT - 1.5,
            "ytick.labelsize": BASE_FONT - 1.5,
            "legend.fontsize": BASE_FONT - 1.5,
        }
    )

    wanted = [
        "fig_softmax_scaling",
        "fig_activations",
        "fig_adam_two_problems",
        "fig_collectives",
        "fig_causal_mask",
        "fig_rope",
        "fig_param_breakdown",
        "fig_kv_cache",
        "fig_training_memory",
        "fig_lr_schedules",
        "fig_scaling_laws",
        "fig_arithmetic_intensity",
        "fig_sampling",
        "fig_precision_formats",
        "fig_speculative",
        "fig_tokenizer_tradeoff",
        "fig_kv_cache_schemes",
        "fig_attention_patterns",
        "fig_fp8_scaling",
        "fig_muon",
        "fig_pd_disaggregation",
        "fig_grpo_advantage",
        "fig_moe",
        "fig_test_time_compute",
        "fig_sparse_attention",
        "fig_agent_horizon",
        "fig_attention_dataflow",
        "fig_attention_weighting",
        "fig_posttraining_map",
        "fig_backprop_linear",
        "fig_training_step",
        "fig_sampling_pipeline",
        "fig_mixed_precision",
        "fig_request_lifecycle",
        "fig_agent_loop",
        "fig_mla_absorption",
        "fig_verifier_vote",
    ]
    for name in wanted:
        getattr(figs, name)()


if __name__ == "__main__":
    main()
