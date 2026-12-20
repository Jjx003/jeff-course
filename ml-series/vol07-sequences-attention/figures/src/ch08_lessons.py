"""Chapter 8: three ways to turn raw text into a lesson.

The sentence is the first sentence of Newton's *Opticks* (lower-cased and cut
after "them"), the corpus of Chapters 2 and 3.
  (a) next-token prediction (GPT): every position predicts the next word;
  (b) masked language modelling (BERT): 15% of positions are chosen; of those,
      80% become [MASK], 10% a random word, 10% are left alone; only chosen
      positions are predicted;
  (c) span corruption (T5): contiguous spans are replaced by sentinel tokens
      and the decoder writes out the missing spans.
The BERT corruption is a seeded random draw: we take the first seed whose draw
shows all three cases (disclosed in the caption). Random replacement words
are drawn from the rest of the book's vocabulary.

  ch08_lessons.pdf
"""
import gzip
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
words = ("my design in this book is not to explain the properties of light "
         "by hypotheses but to propose").split()
n = len(words)
with gzip.open(HERE / "ch02_opticks.txt.gz", "rt", encoding="utf-8") as f:
    vocab = sorted(set(re.findall(r"[a-z]+", f.read().lower())) - set(words))
vocab = [w for w in vocab if 4 <= len(w) <= 8]

# ---- BERT corruption: choose round(0.15 n) positions, then 80/10/10
seed = 0
while True:
    rng = np.random.default_rng(seed)
    k = int(round(0.15 * n))
    chosen = np.sort(rng.choice(n, k, replace=False))
    fate = rng.choice(3, size=k, p=[0.8, 0.1, 0.1])    # 0 mask, 1 random, 2 keep
    if set(fate) == {0, 1, 2}:
        break
    seed += 1
repl = {int(c): vocab[rng.integers(len(vocab))] for c, f_ in zip(chosen, fate) if f_ == 1}
print("seed", seed, "chosen", chosen, "fate", fate, repl)

# ---- T5 spans (two spans, about 15% of the tokens)
spans = [(4, 5), (13, 15)]          # [start, end) word indices: "book" ; "by hypotheses"
spans = [(3, 5), (13, 15)]          # "this book" ; "by hypotheses"

# ---------------------------------------------------------------- drawing
W_IN = lm.WIDTHS["wide"]
fig = plt.figure(figsize=(W_IN, 2.95))
ax = fig.add_axes([0, 0, 1, 1])
Wpt, Hpt = W_IN * 72, 2.95 * 72
ax.set_xlim(0, Wpt)
ax.set_ylim(0, Hpt)
ax.axis("off")
r = fig.canvas.get_renderer()
FS, PAD, GAP, BOXH = 7.2, 2.4, 2.0, 11.5


def width(s, **kw):
    t = ax.text(0, 0, s, fontsize=FS, **kw)
    bb = t.get_window_extent(renderer=r)
    t.remove()
    return bb.width * 72 / fig.dpi


def token(x, y, s, fc="white", ec="#BBBBBB", tc=lm.INK, w=None, style="normal", lw=0.6):
    w = w if w is not None else width(s, style=style) + 2 * PAD
    ax.add_patch(FancyBboxPatch((x, y - BOXH / 2), w, BOXH,
                                boxstyle="round,pad=0,rounding_size=2.2",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y - 0.4, s, fontsize=FS, ha="center", va="center", color=tc,
            style=style)
    return w


X0 = 40
nxt = words[1:] + ["and"]                      # the sentence goes on: "... and prove them"
slot_strings = [[words[t]] for t in range(n)]
for c, f_ in zip(chosen, fate):
    slot_strings[c].append({0: "[MASK]", 1: repl.get(int(c), ""), 2: words[c]}[f_])
base_w = [max(width(s_) for s_ in ss) + 2 * PAD for ss in slot_strings]
xs = X0 + np.concatenate([[0], np.cumsum(np.array(base_w) + GAP)[:-1]])
print("row width pt", xs[-1] + base_w[-1], "of", Wpt)
ACC = lm.ACCENT
light = "#F7EEEC"


def rowlabel(y, s, col=lm.GRAY):
    ax.text(X0 - 5, y, s, fontsize=7, ha="right", va="center", color=col, style="italic")


def title(y, s):
    ax.text(4, y, s, fontsize=8.5, ha="left", va="bottom", color=lm.INK)


# (a) GPT
ya_t, ya_i, ya_o = Hpt - 13, Hpt - 30, Hpt - 46
title(ya_t, "(a) GPT: every word is the target for the words before it")
rowlabel(ya_i, "text")
for t in range(n):
    token(xs[t], ya_i, words[t], w=base_w[t], fc=light if t else "white",
          ec=ACC if t else "#BBBBBB", tc=ACC if t else lm.INK)
    if t + 1 < n:
        x1, x2 = xs[t] + base_w[t] / 2, xs[t + 1] + base_w[t + 1] / 2
        ax.annotate("", xy=(x2 - 1.5, ya_i - BOXH / 2 - 0.6), xytext=(x1 + 1.5, ya_i - BOXH / 2 - 0.6),
                    arrowprops=dict(arrowstyle="-|>", color=ACC, lw=0.55, mutation_scale=5,
                                    shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=0.55"))
ax.text(X0, ya_o - 5, "each arrow is one prediction: 17 lessons from 18 words, all computed in one pass",
        fontsize=7, va="center", color=lm.GRAY, style="italic")

# (b) BERT
yb_t, yb_i, yb_o = ya_o - 27, ya_o - 42, ya_o - 64
title(yb_t, "(b) BERT: corrupt 15% of the words, predict only those")
rowlabel(yb_i, "input")
rowlabel(yb_o, "target")
cols = {0: (ACC, "white"), 1: (lm.CORAL, "white"), 2: (lm.GOLD, lm.INK)}
for t in range(n):
    if t in chosen:
        f_ = fate[list(chosen).index(t)]
        fc, tc = cols[f_]
        s = {0: "[MASK]", 1: repl.get(t, ""), 2: words[t]}[f_]
        token(xs[t], yb_i, s, fc=fc, ec=fc, tc=tc, w=base_w[t])
        token(xs[t], yb_o, words[t], fc=light, ec=ACC, tc=ACC, w=base_w[t])
        ax.annotate("", xy=(xs[t] + base_w[t] / 2, yb_o + BOXH / 2 + 0.5),
                    xytext=(xs[t] + base_w[t] / 2, yb_i - BOXH / 2 - 0.5),
                    arrowprops=dict(arrowstyle="-|>", color=ACC, lw=0.5,
                                    mutation_scale=5, shrinkA=0, shrinkB=0))
    else:
        token(xs[t], yb_i, words[t], w=base_w[t])
        ax.text(xs[t] + base_w[t] / 2, yb_o, "\u00b7", fontsize=9, ha="center",
                va="center", color="#BBBBBB")
# legend for fates
lx, ly = X0, yb_o - 17
for f_, lab in [(0, "replaced by [MASK] (80%)"), (1, "replaced by a random word (10%)"),
                (2, "left unchanged (10%)")]:
    fc, _ = cols[f_]
    ax.add_patch(FancyBboxPatch((lx, ly - 3.5), 9, 7, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fc, ec=fc))
    ax.text(lx + 12, ly - 0.3, lab, fontsize=7, va="center", color=lm.INK)
    lx += 22 + width(lab) * 0.96

# (c) T5
yc_t, yc_i, yc_o = ly - 27, ly - 42, ly - 64
title(yc_t, "(c) T5: drop whole spans, write them out")
rowlabel(yc_i, "encoder\ninput")
rowlabel(yc_o, "decoder\ntarget")
sent = ["\u27e8X\u27e9", "\u27e8Y\u27e9", "\u27e8Z\u27e9"]
x = X0
t = 0
si = 0
while t < n:
    if si < len(spans) and t == spans[si][0]:
        x += token(x, yc_i, sent[si], fc=lm.PURPLE, ec=lm.PURPLE, tc="white") + GAP
        t = spans[si][1]
        si += 1
    else:
        x += token(x, yc_i, words[t]) + GAP
        t += 1
x = X0
for si, (a, b) in enumerate(spans):
    x += token(x, yc_o, sent[si], fc=lm.PURPLE, ec=lm.PURPLE, tc="white") + GAP
    for t in range(a, b):
        x += token(x, yc_o, words[t], fc=light, ec=ACC, tc=ACC) + GAP
x += token(x, yc_o, sent[len(spans)], fc=lm.PURPLE, ec=lm.PURPLE, tc="white") + GAP
print("bottom", yc_o - BOXH / 2)
lm.save(fig, __file__, "ch08_lessons")
