"""Chapter 8: one block, three wirings -- the attention patterns of the families.

Rows are queries, columns are keys; a filled cell means "query t may attend
to key s". Computed directly from the definitions.
  (a) bidirectional (encoder, BERT): every cell allowed;
  (b) causal (decoder, GPT): s <= t;
  (c) prefix / encoder-decoder (T5): the first m = 4 positions (the input)
      see each other freely; the last 4 (the output) see the whole input and
      the earlier outputs.

  ch08_masks.pdf
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

n, m = 8, 4
t, s = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
masks = [np.ones((n, n), bool), s <= t, (s < m) | ((t >= m) & (s <= t))]
masks[2][:m, m:] = False
for M in masks:
    print(M.astype(int), M.sum())

labs_plain = [f"$x_{{{i + 1}}}$" for i in range(n)]
labs_pre = [f"$x_{{{i + 1}}}$" for i in range(m)] + [f"$y_{{{i + 1}}}$" for i in range(n - m)]
titles = ["(a) bidirectional: BERT", "(b) causal: GPT", "(c) prefix / encoder\u2013decoder: T5"]
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.6),
                         gridspec_kw=dict(wspace=0.22))
for p, (ax, M) in enumerate(zip(axes, masks)):
    labs = labs_pre if p == 2 else labs_plain
    for i in range(n):
        for j in range(n):
            if M[i, j]:
                col = lm.ACCENT
                if p == 2 and i >= m and j < m:
                    col = lm.PURPLE          # output reading the input (cross-attention)
                elif p == 2 and i >= m:
                    col = lm.CORAL           # output reading earlier output
            else:
                col = "#EFEFEF"
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, facecolor=col, edgecolor="white", lw=1.2))
    for k, lab in enumerate(labs):
        ax.text(k + 0.5, 0.25, lab, ha="center", va="bottom", fontsize=7.5, color=lm.INK)
        ax.text(-0.25, -k - 0.5, lab, ha="right", va="center", fontsize=7.5, color=lm.INK)
    if p == 2:
        ax.plot([m, m], [0, -n], color=lm.INK, lw=0.8)
        ax.plot([0, n], [-m, -m], color=lm.INK, lw=0.8)
    ax.set_xlim(-1.3, n + 0.1)
    ax.set_ylim(-n - 1.9, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titles[p], loc="left", fontsize=8.5, pad=2)
    ax.text(n / 2, -n - 0.35, f"{M.sum()} of {n * n} allowed", ha="center", va="top",
            fontsize=7.5, color=lm.GRAY, style="italic")
lm.save(fig, __file__, "ch08_masks")
