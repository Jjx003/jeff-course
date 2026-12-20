"""Chapter 8: filling a blank is easier than predicting the next character.

Corpus: the same cleaned *Opticks* text as Chapters 2 and 3
(ch02_opticks.txt.gz), reduced to Shannon's 27 symbols (a-z and space), with
Chapter 3's split (blocks of 5,000 characters, every tenth block held out:
50,000 validation characters).

Two families of counting models, smoothed identically with Chapter 3's
interpolated absolute discounting (D = 0.75), backing off one context
character at a time:
  left-only : predict c_t from the k characters before it      (GPT's view)
  two-sided : predict c_t from ceil(k/2) characters before and
              floor(k/2) characters after it                     (BERT's view)

  ch08_blank.pdf  (a) validation bits per character against the total number
                  of context characters k; (b) per-character surprisal along a
                  validation passage for the two k = 6 models.
"""
import gzip
import math
import pathlib
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
A, D, KMAX = 27, 0.75, 8

with gzip.open(HERE / "ch02_opticks.txt.gz", "rt", encoding="utf-8") as f:
    text = f.read().lower().replace("'", "")
text = re.sub(r" +", " ", re.sub(r"[^a-z]+", " ", text)).strip()
blocks = [text[i:i + 5000] for i in range(0, len(text), 5000)]
tr = "".join(b for j, b in enumerate(blocks) if j % 10 != 9)
va = "".join(b for j, b in enumerate(blocks) if j % 10 == 9)


def orders(two_sided):
    """Back-off chain of (left, right) context sizes, from k = KMAX down to 0."""
    return [((j + 1) // 2, j // 2) if two_sided else (j, 0) for j in range(KMAX, -1, -1)]


def train(chain):
    tables = {}
    for a, b in chain:
        c = Counter(text_key for text_key in
                    ((tr[i - a:i], tr[i + 1:i + 1 + b], tr[i]) for i in range(a, len(tr) - b)))
        tot, typ = Counter(), Counter()
        for (lft, rgt, _), v in c.items():
            tot[(lft, rgt)] += v
            typ[(lft, rgt)] += 1
        tables[(a, b)] = (c, tot, typ)
    return tables


def prob(tables, chain, i, ch, start):
    """p(ch at position i of va), using the chain from index `start` downwards."""
    p = 1.0 / A
    for a, b in reversed(chain[start:]):
        c, tot, typ = tables[(a, b)]
        key = (va[i - a:i], va[i + 1:i + 1 + b])
        n = tot[key]
        if n:
            p = max(c[key + (ch,)] - D, 0) / n + D * typ[key] / n * p
    return p


res = {}
surp = {}
for name, two in [("left", False), ("two", True)]:
    chain = orders(two)
    tables = train(chain)
    res[name] = []
    for k in range(KMAX + 1):
        start = KMAX - k
        s = np.array([-math.log2(prob(tables, chain, i, va[i], start))
                      for i in range(KMAX, len(va) - KMAX)])
        res[name].append(s.mean())
        if k == 6:
            surp[name] = s
    print(name, np.round(res[name], 3))

# ---------------------------------------------------------------- figure
fig, (ax, bx) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(width_ratios=[1, 2.1], wspace=0.22))
ks = np.arange(KMAX + 1)
ax.plot(ks, res["left"], "-o", color=lm.CORAL, ms=3.2, label="left only")
ax.plot(ks, res["two"], "-o", color=lm.ACCENT, ms=3.2)
ax.set_xlabel("characters of context, $k$")
ax.set_ylabel("bits per character")
ax.set_ylim(0, 4.3)
ax.set_xticks(ks)
ax.text(5.6, res["left"][6] + 0.28, "left only\n(next character)", color=lm.CORAL,
        fontsize=8, ha="center", va="bottom")
ax.text(5.9, res["two"][6] + 0.25, "both sides\n(fill the blank)", color=lm.ACCENT,
        fontsize=8, ha="center", va="bottom")
ax.set_title("(a) held-out cross-entropy", loc="left", fontsize=8.5)

# (b) surprisal along a passage
phrase = "colour is one and the same whether it be white"
p0 = va.find(" " + phrase) + 1
assert va[p0:p0 + len(phrase)] == phrase
idx = np.arange(p0 - KMAX, p0 - KMAX + len(phrase))     # surp[j] is va[KMAX + j]
chars = [va[KMAX + j] for j in idx]
x = np.arange(len(idx))
bx.bar(x - 0.2, surp["left"][idx], width=0.4, color=lm.CORAL, alpha=0.85)
bx.bar(x + 0.2, surp["two"][idx], width=0.4, color=lm.ACCENT)
for j, ch in enumerate(chars):
    bx.text(j, -0.35, "\u2423" if ch == " " else ch, ha="center", va="top", fontsize=8,
            family="monospace", color=lm.INK if ch != " " else lm.GRAY)
bx.set_xlim(-0.7, len(idx) + 4.2)
bx.set_ylim(-1.3, max(surp["left"][idx].max(), surp["two"][idx].max()) + 0.6)
bx.set_xticks([])
bx.spines["bottom"].set_visible(False)
bx.axhline(0, color="#777777", lw=0.6)
bx.set_yticks([0, 2, 4, 6])
bx.spines["left"].set_bounds(0, 8)
for nm, col, dx in [("left", lm.CORAL, 0), ("two", lm.ACCENT, 0)]:
    m = surp[nm][idx].mean()
    bx.plot([-0.6, len(idx) - 0.3], [m, m], color=col, lw=0.8, ls=(0, (3, 2)))
bx.text(len(idx) - 0.1, surp["left"][idx].mean(), "mean %.1f" % surp["left"][idx].mean(), color=lm.CORAL, fontsize=7.5, ha="left", va="center", linespacing=0.95)
bx.text(len(idx) - 0.1, surp["two"][idx].mean() + 0.25, "mean %.1f" % surp["two"][idx].mean(), color=lm.ACCENT, fontsize=7.5, ha="left", va="center", linespacing=0.95)
bx.set_ylabel("surprisal (bits)")
bx.set_title("(b) cost of each character, $k=6$", loc="left", fontsize=8.5)
print("passage:", repr("".join(chars)))
print("left mean on passage", surp["left"][idx].mean(), "two", surp["two"][idx].mean())
lm.save(fig, __file__, "ch08_blank")
