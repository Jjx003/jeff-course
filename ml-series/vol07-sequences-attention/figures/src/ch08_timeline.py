"""Chapter 8: the three families, 2017-2023.

Each point is a model at the date of its first public release (arXiv preprint
or announcement) and the parameter count stated by its authors for the largest
version. Recurrent pretrained models (ULMFiT, ELMo) and ChatGPT (size never
published) are marked on the time axis only.

  ch08_timeline.pdf
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

ENC, DEC, ED = lm.BLUE, lm.ACCENT, lm.PURPLE
# name, year, month, parameters, family colour, label offset (points), ha
models = [
    ("Transformer", 2017, 6, 213e6, ED, (0, -11), "center"),
    ("GPT", 2018, 6, 117e6, DEC, (6, -3), "left"),
    ("BERT", 2018, 10, 340e6, ENC, (0, 7), "center"),
    ("GPT-2", 2019, 2, 1.5e9, DEC, (0, 7), "center"),
    ("RoBERTa", 2019, 7, 355e6, ENC, (0, -12), "center"),
    ("T5", 2019, 10, 11e9, ED, (0, 7), "center"),
    ("ELECTRA", 2020, 3, 335e6, ENC, (0, 7), "center"),
    ("GPT-3", 2020, 5, 175e9, DEC, (0, 7), "center"),
    ("Chinchilla", 2022, 3, 70e9, DEC, (-5, -3), "right"),
    ("PaLM", 2022, 4, 540e9, DEC, (0, 7), "center"),
    ("UL2", 2022, 5, 20e9, ED, (5, -3), "left"),
    ("LLaMA", 2023, 2, 65e9, DEC, (0, -12), "center"),
]
axis_only = [("ULMFiT", 2018, 1, lm.GRAY, False), ("ELMo", 2018, 2, lm.GRAY, False),
             ("ChatGPT", 2022, 11, DEC, True)]


def yr(y, m):
    return y + (m - 0.5) / 12


fig, ax = lm.figure("wide", aspect=0.42)
for name, y, mo, p, col, off, ha in models:
    ax.scatter(yr(y, mo), p, s=26, color=col, zorder=3, edgecolor="white", lw=0.6)
    ax.annotate(name, (yr(y, mo), p), xytext=off, textcoords="offset points", ha=ha,
                va="bottom" if off[1] > 0 else ("top" if off[1] < -5 else "center"),
                fontsize=7.5, color=col)
ax.set_yscale("log")
ax.set_ylim(3e7, 3e12)
ax.set_xlim(2017.05, 2023.6)
ax.set_yticks([1e8, 1e9, 1e10, 1e11, 1e12])
ax.set_yticklabels(["100M", "1B", "10B", "100B", "1T"])
ax.set_ylabel("parameters (largest version)")
ax.set_xticks(range(2018, 2024))
for name, y, mo, col, lab in axis_only:
    x = yr(y, mo)
    ax.plot([x, x], [3e7, 6e7], color=col, lw=1.4, solid_capstyle="butt")
    if lab:
        ax.text(x, 7e7, name, rotation=90, fontsize=7, color=col, ha="center", va="bottom")
ax.text(yr(2018, 1.5) - 0.1, 6.5e7, "ULMFiT, ELMo", rotation=90, fontsize=7, color=lm.GRAY,
        ha="center", va="bottom")
# family key
for k, (lab, col) in enumerate([("encoder", ENC), ("decoder", DEC),
                                ("encoder\u2013decoder", ED), ("recurrent", lm.GRAY)]):
    ax.scatter(2017.2, 1.2e12 / 3.2 ** k, s=22, color=col, edgecolor="white", lw=0.6)
    ax.text(2017.32, 1.2e12 / 3.2 ** k, lab, fontsize=7.5, color=col, va="center")
lm.save(fig, __file__, "ch08_timeline")
