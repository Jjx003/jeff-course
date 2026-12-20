"""Chapter 2: two published pretraining mixtures.

Figure ch02_mixtures:
  (a) sampling weights (share of training tokens) for GPT-3 (Brown et al. 2020,
      Table 2.2; rounded weights as published, which sum to 101%) and LLaMA
      (Touvron et al. 2023, Table 1).
  (b) epochs: how many times each source was passed over during training, as
      published in the same tables.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT

gpt3 = [("Common Crawl\n(filtered)", 60, 0.44, "web"), ("WebText2", 22, 2.9, "web+"),
        ("Books1", 8, 1.9, "books"), ("Books2", 8, 0.43, "books"), ("Wikipedia", 3, 3.4, "wiki")]
llama = [("CommonCrawl", 67.0, 1.10, "web"), ("C4", 15.0, 1.06, "web+"), ("GitHub", 4.5, 0.64, "code"),
         ("Wikipedia", 4.5, 2.45, "wiki"), ("Books", 4.5, 2.23, "books"), ("ArXiv", 2.5, 1.06, "sci"),
         ("StackExchange", 2.0, 1.03, "qa")]
col = {"web": "#CFC6DA", "web+": "#9C88B4", "books": lm.CORAL, "wiki": lm.GOLD,
       "code": lm.GREEN, "sci": lm.BLUE, "qa": lm.PURPLE}

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.35))
ax = fig.add_axes([0.0, 0.60, 1.0, 0.37])
ax2 = fig.add_axes([0.36, 0.08, 0.62, 0.40])

for yrow, (name, mix) in zip([1, 0], [("GPT-3 (2020)", gpt3), ("LLaMA (2023)", llama)]):
    x = 0
    for lab, w, ep, kind in mix:
        ax.barh(yrow, w, left=x, color=col[kind], height=0.56, edgecolor="white", lw=0.8)
        short = lab.split("\n")[0]
        dark = kind in ("web+", "books", "code", "sci", "qa")
        if w >= 10:
            ax.text(x + w / 2, yrow, f"{short}  {w:g}%", ha="center", va="center", fontsize=7,
                    color="white" if dark else lm.INK)
        elif w >= 3 and name.startswith("GPT"):
            ax.text(x + w / 2, yrow, f"{w:g}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else lm.INK)
        x += w
    ax.text(-1.5, yrow, name, ha="right", va="center", fontsize=8)
ax.text(101, -0.42, "small LLaMA slices: GitHub, Wikipedia, Books 4.5% each; ArXiv 2.5%; StackExchange 2%",
        fontsize=6.6, color="#555555", ha="right", va="top")
# colour key
key = [("web", "filtered web"), ("web+", "curated web"), ("books", "books"), ("wiki", "Wikipedia"),
       ("code", "code"), ("sci", "papers"), ("qa", "Q&A")]
kx = -24
for kind, lab in key:
    ax.add_patch(plt.Rectangle((kx, -1.12), 2.6, 0.26, color=col[kind], clip_on=False))
    ax.text(kx + 3.4, -0.99, lab, fontsize=6.8, va="center")
    kx += 3.4 + 1.3 * len(lab) + 4.0
ax.set_xlim(-24, 101.5)
ax.set_ylim(-1.2, 1.75)
ax.axis("off")
ax.text(-24, 1.75, "(a) share of training tokens", fontsize=8.5, va="top")

rows = [("Wikipedia", 3.4, 2.45, "wiki"), ("Books", None, 2.23, "books"), ("Books1", 1.9, None, "books"),
        ("WebText2", 2.9, None, "web+"), ("C4", None, 1.06, "web+"), ("ArXiv", None, 1.06, "sci"),
        ("StackExchange", None, 1.03, "qa"), ("Common Crawl", 0.44, 1.10, "web"),
        ("GitHub", None, 0.64, "code"), ("Books2", 0.43, None, "books")]
for i, (lab, g, l, kind) in enumerate(rows):
    y = len(rows) - 1 - i
    xs = [v for v in (g, l) if v is not None]
    ax2.plot([min(xs), max(xs)], [y, y], color="#DDDDDD", lw=1.2, zorder=0)
    if g is not None:
        ax2.plot(g, y, "s", color=lm.GRAY, ms=4.2)
    if l is not None:
        ax2.plot(l, y, "o", color=A, ms=4.5)
    ax2.text(-0.12, y, lab, ha="right", va="center", fontsize=7.2)
ax2.axvline(1, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax2.text(1.04, len(rows) - 0.35, "seen once", fontsize=7, color="#666666")
ax2.set_xlim(0, 3.6)
ax2.set_ylim(-0.6, len(rows) - 0.2)
ax2.set_yticks([])
ax2.spines["left"].set_visible(False)
ax2.set_xlabel("epochs (passes over the source)")
ax2.plot([2.55], [2.4], "s", color=lm.GRAY, ms=4.2); ax2.text(2.65, 2.4, "GPT-3", fontsize=7, va="center")
ax2.plot([2.55], [1.5], "o", color=A, ms=4.5); ax2.text(2.65, 1.5, "LLaMA", fontsize=7, va="center")
fig.text(0.0, 0.50, "(b) how often each source is repeated", fontsize=8.5, va="bottom")
lm.save(fig, __file__, "ch02_mixtures")
