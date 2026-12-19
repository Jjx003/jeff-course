"""Chapter 1: byte-level BPE trained on a real (small) corpus.
Figures:
  ch01_merge_strips - one sentence (not in the corpus) tokenized with the
                      first 0, 30, 300 and 3000 merges.
  ch01_merge_stats  - (a) how often the chosen pair occurred, at each merge;
                      (b) bytes per token on the corpus vs vocabulary size.
Corpus: frozen snapshot of this series' own prose (see ch01_bpelib.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch01_bpelib import BPE, load_corpus, show, draw_chips

lm.setup(accent="4A235A")
A = lm.ACCENT

text = load_corpus()
NM = 8000
bpe = BPE().train(text, NM)
nbytes = len(text.encode("utf-8"))
nwords = len(text.split())


def fig_strips():
    S = "The network learns to predict the next word."
    ks = [0, 30, 300, 3000]
    W, H = 4.6, 2.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for r, k in enumerate(ks):
        t = bpe.truncated(k)
        labs = [show(b) for b in t.pieces(S)]
        ytxt = H - 0.1 - r * 0.58
        ax.text(0.02, ytxt, f"{k:,} merges (vocabulary {256 + k:,})", fontsize=7.6, color=A, va="top")
        ax.text(W - 0.02, ytxt, f"{len(labs)} tokens", fontsize=7.6, color=lm.INK, va="top", ha="right")
        draw_chips(ax, 0.02, ytxt - 0.33, labs, h=0.2, charw=0.057 if k else 0.052, pad=0.014 if k else 0.011, gap=0.014 if k else 0.011,
                   fontsize=6.9, colors=["#EEEAF2", "#F8F0DC"], edges=[A, lm.GOLD])
        print(k, len(labs), labs)
    lm.save(fig, __file__, "ch01_merge_strips")


def fig_stats():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                                  gridspec_kw=dict(wspace=0.55))
    k = np.arange(1, NM + 1)
    c = np.array(bpe.counts)
    ax.loglog(k, c, color=A, lw=1.4)
    marks = [(1, (3, 80000)), (4, (20, 25000)), (100, (300, 3500)), (1000, (2.2, 40)), (7999, (2.2, 3.2))]
    for m, xy in marks:
        tok = show(bpe.vocab[255 + m])
        ax.plot([m], [c[m - 1]], "o", ms=3, color=lm.CORAL, zorder=4)
        lm.annotate(ax, f"#{m:,} \u201c{tok}\u201d", xy=(m, c[m - 1]), xytext=xy, color=lm.CORAL)
    ax.set_xlabel("merge number", labelpad=1)
    ax.set_ylabel("times the pair occurred", labelpad=1)
    ax.set_title("(a) diminishing returns", fontsize=8.5, loc="left")
    ax.set_ylim(1, 2.5e5)
    ks = np.unique(np.round(np.logspace(0, np.log10(NM), 28)).astype(int))
    ks = np.concatenate([[0], ks])
    bpt = []
    for kk in ks:
        bpt.append(nbytes / len(bpe.truncated(int(kk)).encode(text)))
    bpt = np.array(bpt)
    V = 256 + ks
    ax2.semilogx(V, bpt, color=A, lw=1.6, marker="o", ms=2)
    ax2.set_xticks([256, 1000, 3000, 8000]); ax2.set_xticklabels(["256", "1k", "3k", "8k"])
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel("vocabulary size", labelpad=1)
    ax2.set_ylabel("bytes per token", labelpad=1)
    sec = ax2.secondary_yaxis("right", functions=(lambda b: (nbytes / nwords) / np.maximum(b, 1e-3),
                                                  lambda t: (nbytes / nwords) / np.maximum(t, 1e-3)))
    sec.set_ylabel("tokens per word", labelpad=2)
    sec.set_yticks([1.25, 1.5, 2, 3, 6])
    sec.set_yticklabels(["1.25", "1.5", "2", "3", "6"])
    ax2.spines["right"].set_visible(True)
    ax2.set_title("(b) longer pieces", fontsize=8.5, loc="left")
    ax2.set_ylim(0.8, 5.2)
    print("bytes/token at", list(zip(V[::6], np.round(bpt[::6], 2))), "final", bpt[-1])
    lm.save(fig, __file__, "ch01_merge_stats")


fig_strips()
fig_stats()
