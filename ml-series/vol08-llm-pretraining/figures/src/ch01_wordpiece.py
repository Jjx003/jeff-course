"""Chapter 1: what BPE and WordPiece would merge first.
Figure ch01_wordpiece: every adjacent pair of lowercase letters inside words
of the corpus, placed by its count (x) and by the WordPiece-style score
observed/expected = N c_ab / (c_a c_b) (y). BPE picks the rightmost pairs;
WordPiece picks the highest.
Corpus: frozen snapshot of this series' own prose (see ch01_bpelib.py).
"""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch01_bpelib import load_corpus

lm.setup(accent="4A235A")
A = lm.ACCENT

text = load_corpus().lower()
wc = Counter(re.findall(r"[a-z]+", text))
uni, pair = Counter(), Counter()
for w, c in wc.items():
    for ch in w:
        uni[ch] += c
    for a, b in zip(w, w[1:]):
        pair[(a, b)] += c
N = sum(uni.values())
P = list(pair)
cnt = np.array([pair[p] for p in P], float)
ratio = np.array([N * pair[p] / (uni[p[0]] * uni[p[1]]) for p in P])

top_bpe = np.argsort(-cnt)[:5]
top_wp = np.argsort(-ratio)[:5]
print("BPE picks", [("".join(P[i]), int(cnt[i]), round(ratio[i], 1)) for i in top_bpe])
print("WordPiece picks", [("".join(P[i]), int(cnt[i]), round(ratio[i], 1)) for i in top_wp])
print("N", N, "pairs", len(P), "q,u counts", uni["q"], uni["u"], pair[("q", "u")])

fig, ax = lm.figure("text", aspect=0.56)
ax.scatter(cnt, ratio, s=5, color="#C9BED3", lw=0, zorder=2)
ax.axhline(1, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(1.1, 1.25, "as often as chance predicts", fontsize=7, color=lm.GRAY,
        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=4)
ax.scatter(cnt[top_bpe], ratio[top_bpe], s=16, color=lm.BLUE, zorder=3)
ax.scatter(cnt[top_wp], ratio[top_wp], s=16, color=lm.CORAL, zorder=3)
offs_b = {"th": (-14, 6), "he": (4, 4), "in": (4, -9), "an": (-14, -10), "er": (4, -8)}
ax.annotate("th he in an er", xy=(1.3e4, 1.75), xytext=(1.6e3, 0.17), fontsize=7.5, color=lm.BLUE,
            family="DejaVu Sans Mono",
            arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=0.8, shrinkB=3,
                            connectionstyle="arc3,rad=0.2"))
for i in top_wp:
    lab = "".join(P[i])
    ax.annotate(lab, (cnt[i], ratio[i]), textcoords="offset points", xytext=(4, 2),
                fontsize=7.5, color=lm.CORAL, family="DejaVu Sans Mono")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("pair count $c_{ab}$  (BPE picks the largest)", labelpad=1)
ax.set_ylabel("observed / expected", labelpad=1)
ax.text(1.0, 30, "WordPiece picks\nthe highest", color=lm.CORAL, fontsize=7.5, ha="left")
ax.text(1.6e3, 0.035, "BPE picks the\nrightmost", color=lm.BLUE, fontsize=7.5, ha="left")
ax.set_ylim(5e-3, 150)
lm.save(fig, __file__, "ch01_wordpiece")
