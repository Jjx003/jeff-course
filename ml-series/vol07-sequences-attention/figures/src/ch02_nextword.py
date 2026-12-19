"""Chapter 2: Shannon's guessing game on Newton's Opticks.

Next-word distributions, estimated by counting in the training text, after
longer and longer contexts: (nothing), "the", "the rays", "the rays of".
Produces ch02_nextword.pdf (four small panels). Each panel shows the six most
likely next words, the number of times the context occurs, and the entropy of
the full next-word distribution in bits.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter
import numpy as np
import lmstyle as lm
from ch02_corpus import split, vocab, unkify, BOS, EOS

lm.setup(accent="7B241C")
tr, _, _ = split()
V = vocab(tr)
tr = unkify(tr, V)
contexts = [(), ("the",), ("the", "rays"), ("the", "rays", "of")]
follow = {h: Counter() for h in contexts}
for s in tr:
    t = [BOS] * 3 + s + [EOS]
    for i in range(3, len(t)):
        for h in contexts:
            k = len(h)
            if tuple(t[i - k:i]) == h:
                follow[h][t[i]] += 1

fig, axes = lm.figure("wide", aspect=0.36, ncols=4)
fig.subplots_adjust(wspace=0.95)
shades = [lm.GRAY, "#B07A70", "#9A4A40", lm.ACCENT]
for ax, h, col in zip(axes, contexts, shades):
    d = follow[h]
    tot = sum(d.values())
    H = -sum(v / tot * math.log2(v / tot) for v in d.values())
    top = d.most_common(6)
    words = [w for w, _ in top][::-1]
    probs = [v / tot for _, v in top][::-1]
    ax.barh(range(len(words)), probs, color=col, height=0.68)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels([w.replace("</s>", "(end)") for w in words], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.72)
    ax.set_xticks([0, 0.3, 0.6])
    ax.tick_params(axis="x", labelsize=7)
    for i, p in enumerate(probs):
        ax.text(p + 0.02, i, f"{p:.2f}", va="center", fontsize=7, color=lm.INK)
    ctx = "(no context)" if not h else "“" + " ".join(h) + " …”"
    ax.set_title(ctx, loc="left", fontsize=8.5, color=col)
    ax.text(0.0, -0.16, f"{tot:,} cases\n{H:.1f} bits ($\\approx\\,${2**H:,.0f} choices)",
            transform=ax.transAxes, fontsize=7, color=lm.INK, va="top")
    print(h, tot, len(d), round(H, 2), round(2 ** H, 1), top)
lm.save(fig, __file__, "ch02_nextword")
