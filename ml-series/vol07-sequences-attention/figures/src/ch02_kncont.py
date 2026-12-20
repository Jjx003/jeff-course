"""Chapter 2: why Kneser-Ney uses continuation counts.

For every word of the training vocabulary, plot how often it occurs (its unigram
count c(w)) against how many *distinct* words precede it, N1+(. w). Most words
lie in a broad band, but a word such as "inch", which occurs only in the phrase
"an inch", sits far below: frequent, yet it completes only one context.
Produces ch02_kncont.pdf (margin figure).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter
import numpy as np
import lmstyle as lm
from ch02_corpus import split, vocab, unkify, BOS, EOS, UNK

lm.setup(accent="7B241C")
tr, _, _ = split()
V = vocab(tr)
tr = unkify(tr, V)

big = Counter()
for s in tr:
    t = [BOS] + s + [EOS]
    big.update(zip(t, t[1:]))
count, preds = Counter(), Counter()
for (v, w), k in big.items():
    count[w] += k
    preds[w] += 1
words = [w for w in count if w not in (EOS, UNK)]
x = np.array([count[w] for w in words])
y = np.array([preds[w] for w in words])
for w in ("inch", "particles", "the"):
    print(w, count[w], preds[w])

fig, ax = lm.figure("margin", aspect=1.0)
ax.scatter(x, y, s=2.5, color=lm.GRAY, alpha=0.45, lw=0, rasterized=True)
for w, col, dx, dy, ha, va in (("particles", lm.BLUE, 0.55, 2.2, "right", "bottom"),
                               ("inch", lm.ACCENT, 1.7, 1.25, "left", "center")):
    ax.plot(count[w], preds[w], "o", color=col, ms=4, zorder=3)
    ax.text(count[w] * dx, preds[w] * dy, f"{w}\n({count[w]}, {preds[w]})", color=col,
            fontsize=7.5, ha=ha, va=va, linespacing=1.0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.5, 1.2e4)
ax.set_ylim(0.55, 2e3)
ax.set_xlabel("count $c(w)$", fontsize=8)
ax.set_ylabel(r"distinct predecessors", fontsize=8)
ax.tick_params(labelsize=7.5)
lm.save(fig, __file__, "ch02_kncont")
