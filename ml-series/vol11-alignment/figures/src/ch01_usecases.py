"""Ch 1: what API users asked for.

Use-case categories of the prompts in the InstructGPT reward-model/API
prompt dataset, as published in Table 1 of Ouyang et al. (2022). The prompts
were submitted through the Playground to early (supervised) InstructGPT models.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
cats = ["Generation", "Open QA", "Brainstorming", "Chat", "Rewrite",
        "Summarization", "Classification", "Other", "Closed QA", "Extract"]
pct = np.array([45.6, 12.4, 11.2, 8.4, 6.6, 4.2, 3.5, 3.5, 2.6, 1.9])
open_ended = {"Generation", "Open QA", "Brainstorming", "Chat", "Rewrite"}
fig, ax = lm.figure("text", aspect=0.5)
y = np.arange(len(cats))[::-1]
cols = [lm.ACCENT if c in open_ended else "#B8BEC6" for c in cats]
ax.barh(y, pct, color=cols, height=0.68)
for yi, v in zip(y, pct):
    ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=7.5)
ax.set_yticks(y)
ax.set_yticklabels(cats)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 52)
ax.set_xlabel("share of API prompts (%)")
ax.text(20, 6.2, "open-ended requests:\nno single right answer", color=lm.ACCENT,
        fontsize=8, va="center")
ax.text(20, 2.0, "classic NLP benchmark\ntasks: a small minority", color=lm.GRAY,
        fontsize=8, va="center")
lm.save(fig, __file__, "ch01_usecases")
