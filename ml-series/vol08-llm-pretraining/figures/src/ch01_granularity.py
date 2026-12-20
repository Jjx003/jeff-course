"""Chapter 1: three ways to cut the same sentence, and the strawberry margin figure.
Figures:
  ch01_granularity - one sentence as characters, as words (vocabulary = words
                     seen at least twice in the corpus), and as byte-level BPE
                     pieces (4,000 merges trained on the corpus).
  ch01_strawberry  - margin figure: ' strawberry' as our BPE pieces and ids.
Corpus: frozen snapshot of this series' own prose (see ch01_bpelib.py).
"""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from collections import Counter
import matplotlib.pyplot as plt
import lmstyle as lm
from ch01_bpelib import BPE, load_corpus, show, draw_chips, pretokenize

lm.setup(accent="4A235A")
A = lm.ACCENT

text = load_corpus()
bpe = BPE().train(text, 4000)
wordcount = Counter(re.findall(r"[A-Za-z]+|[^\sA-Za-z]", text))

S = "Tokenizers chop unbelievably long words."


def fig_granularity():
    W, H = 6.4, 1.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    x0 = 1.12
    rows = []
    chars = [c.replace(" ", "\u2423") for c in S]
    words = []
    for w in re.findall(r"[A-Za-z]+|[^\sA-Za-z]", S):
        words.append(w if wordcount[w] >= 2 else "[UNK]")
    sub = [show(b) for b in bpe.pieces(S)]
    rows = [("(a) characters", chars, dict(charw=0.06, pad=0.02, gap=0.017, fontsize=7.0, minw=0.10)),
            ("(b) words", words, dict(charw=0.075, pad=0.06, gap=0.05, fontsize=7.0)),
            ("(c) subwords (BPE)", sub, dict(charw=0.068, pad=0.04, gap=0.035, fontsize=7.0))]
    ys = [1.22, 0.74, 0.26]
    for (name, labs, kw), y in zip(rows, ys):
        ax.text(0.02, y, name, ha="left", va="center", fontsize=8.2, color=lm.INK)
        if name.startswith("(b)"):
            cols = ["#F3E3E3" if l == "[UNK]" else "#EEEAF2" for l in labs]
            eds = [lm.CORAL if l == "[UNK]" else A for l in labs]
            end = draw_chips(ax, x0, y, labs, colors=cols, edges=eds, **kw)
        elif name.startswith("(a)"):
            end = draw_chips(ax, x0, y, labs, colors=["#EEEAF2"], edges=[A], **kw)
        else:
            end = draw_chips(ax, x0, y, labs, colors=["#EEEAF2", "#F8F0DC"], edges=[A, lm.GOLD], **kw)
        ax.text(W - 0.02, y, f"{len(labs)} tokens", ha="right", va="center", fontsize=8,
                color=A)
        print(name, len(labs), round(end, 2), labs)
    lm.save(fig, __file__, "ch01_granularity")


def fig_strawberry():
    W, H = 1.7, 0.78
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ids = bpe.encode(" strawberry")
    labs = [show(bpe.vocab[i]) for i in ids]
    x = 0.08
    xs = []
    for lab in labs:
        w = 0.068 * len(lab) + 0.08
        xs.append((x, w)); x += w + 0.04
    off = (W - (x - 0.04)) / 2 - 0.08
    x = 0.08 + off
    end = draw_chips(ax, x, 0.62, labs, charw=0.068, pad=0.04, gap=0.04, fontsize=7,
                     colors=["#EEEAF2", "#F8F0DC"], edges=[A, lm.GOLD])
    for (xx, w), i in zip(xs, ids):
        ax.text(xx + off + w / 2, 0.27, str(i), ha="center", va="center", fontsize=7,
                color=A, family="DejaVu Sans Mono")
        ax.annotate("", xy=(xx + off + w / 2, 0.34), xytext=(xx + off + w / 2, 0.49),
                    arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.6))
    ax.text(W / 2, 0.07, "what the model receives", ha="center", fontsize=7.0, color=lm.GRAY,
            style="italic")
    print("strawberry", labs, ids)
    lm.save(fig, __file__, "ch01_strawberry")


fig_granularity()
fig_strawberry()
