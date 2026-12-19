"""Chapter 1: BPE training on a seven-word toy corpus, as small multiples.
Figure ch01_bpe_toy: the corpus segmentation after 0, 1, 3, 5, 6 and 8 merges.
Ties between equally frequent pairs are broken by first appearance when the
corpus is read top to bottom, left to right (the rule used in the text).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from collections import Counter
import matplotlib.pyplot as plt
import lmstyle as lm
from ch01_bpelib import draw_chips

lm.setup(accent="4A235A")
A = lm.ACCENT

CORPUS = {"play": 6, "played": 4, "playing": 5, "pray": 2, "praying": 1, "stay": 3, "staying": 2}


def train(corpus, n):
    words = [(list(w), c) for w, c in corpus.items()]
    states = [([list(s) for s, _ in words], None, None)]
    for _ in range(n):
        pairs = Counter()
        for s, c in words:
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += c
        (a, b), cnt = max(pairs.items(), key=lambda kv: kv[1])   # max keeps first on ties
        new = []
        for s, c in words:
            out, i = [], 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(s[i]); i += 1
            new.append((out, c))
        words = new
        states.append(([list(s) for s, _ in words], (a, b), cnt))
    return states


states = train(CORPUS, 8)
counts = list(CORPUS.values())
for k, (segs, p, c) in enumerate(states):
    total = sum(len(s) * n for s, n in zip(segs, counts))
    print(k, p, c, total)

show = [0, 1, 3, 5, 6, 8]
W, H = 6.4, 3.8
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
pw, ph = W / 3, H / 2
for idx, k in enumerate(show):
    col, row = idx % 3, idx // 3
    x0, ytop = col * pw + 0.08, H - row * ph - 0.12
    segs, p, c = states[k]
    if p is None:
        head = "start: single characters"
    else:
        head = f"merge {k}:  {p[0]} + {p[1]} \u2192 {p[0] + p[1]}"
    ax.text(x0, ytop, head, fontsize=7.8, color=A, va="top", weight="bold" if k else None)
    if p is not None:
        ax.text(x0, ytop - 0.17, f"pair seen {c} times", fontsize=7.1, color=lm.GRAY, va="top")
    newtok = p[0] + p[1] if p else None
    for j, (s, n) in enumerate(zip(segs, counts)):
        y = ytop - 0.48 - j * 0.172
        ax.text(x0 + 0.02, y, f"{n}\u00d7", fontsize=7.1, color=lm.GRAY, va="center", ha="left")
        cols = ["#F8E7B8" if t == newtok else "#EEEAF2" for t in s]
        eds = [lm.GOLD if t == newtok else "#9A88A8" for t in s]
        draw_chips(ax, x0 + 0.24, y, s, h=0.14, charw=0.061, pad=0.025, gap=0.022,
                   fontsize=6.9, colors=cols, edges=eds)
    total = sum(len(s) * n for s, n in zip(segs, counts))
    vocab = 12 + k
    ax.text(x0, ytop - 0.48 - 7 * 0.172 + 0.01, f"{total} tokens  \u00b7  vocabulary {vocab}",
            fontsize=7.3, color=lm.INK, va="center")
# thin separators
for col in (1, 2):
    ax.plot([col * pw, col * pw], [0.08, H - 0.08], color="#DDDDDD", lw=0.6)
ax.plot([0.08, W - 0.08], [ph + 0.03, ph + 0.03], color="#DDDDDD", lw=0.6)
lm.save(fig, __file__, "ch01_bpe_toy")
