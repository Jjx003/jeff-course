"""Chapter 1: why word vocabularies fail.
Figure ch01_zipf:
  (a) rank-frequency plot of the words in the corpus (log-log), with a
      reference line of slope -1 (Zipf's law);
  (b) out-of-vocabulary rate on held-out text (the last 20% of the corpus)
      for a word vocabulary made of the V most frequent words of the first
      80%, compared with byte-level BPE, which never meets an unknown symbol.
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
words = re.findall(r"[a-z]+", text)
cnt = Counter(words)
freqs = np.array(sorted(cnt.values(), reverse=True))
ranks = np.arange(1, len(freqs) + 1)

cut = int(0.8 * len(words))
train = Counter(words[:cut]); test = words[cut:]
ranked = [w for w, _ in train.most_common()]
Vs = np.unique(np.round(np.logspace(1, np.log10(len(ranked)), 40)).astype(int))
oov = []
for V in Vs:
    vs = set(ranked[:V])
    oov.append(100 * np.mean([w not in vs for w in test]))
oov = np.array(oov)
print("types", len(cnt), "tokens", len(words), "final OOV", oov[-1])

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.1),
                              gridspec_kw=dict(wspace=0.42))
ax.loglog(ranks, freqs, color=A, lw=1.6)
ref = freqs[0] / ranks
ax.loglog(ranks, ref, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
ax.text(1.15, 40, "dashed line:\nslope $-1$", color=lm.GRAY, fontsize=7)
for w in ["the", "of", "matrix", "gaussian", "placemat"]:
    if w in cnt:
        r = 1 + sorted(cnt.values(), reverse=True).index(cnt[w])
        ax.plot([r], [cnt[w]], "o", ms=3, color=lm.CORAL, zorder=4)
        ax.text(r * 1.35, cnt[w] * 1.25, f"\u201c{w}\u201d", fontsize=7, color=lm.CORAL)
n1 = sum(1 for c in cnt.values() if c == 1)
lm.annotate(ax, f"{n1:,} words\nseen only once", xy=(len(freqs) * 0.7, 1.05),
            xytext=(4, 3), color=lm.INK)
ax.set_xlabel("rank of word", labelpad=1); ax.set_ylabel("count in corpus", labelpad=1)
ax.set_title("(a) Zipf's law", fontsize=8.5, loc="left")
ax.set_ylim(0.7, 3e4)

ax2.semilogx(Vs, oov, color=A, lw=1.6)
ax2.axhline(0, color=lm.GREEN, lw=1.6)
ax2.text(12, -7.5, "byte-level BPE: always 0%", color=lm.GREEN, fontsize=7.5)
lm.annotate(ax2, f"all {len(ranked):,} training\nwords: {oov[-1]:.1f}% unknown", xy=(Vs[-1], oov[-1]), xytext=(11, 4), color=A)
ax2.set_xlabel("word vocabulary size $V$", labelpad=1)
ax2.set_ylabel("unknown words in new text (%)", labelpad=1)
ax2.set_ylim(-11, 85)
ax2.set_title("(b) unknown words", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch01_zipf")
for V in [100, 1000, 5000]:
    vs = set(ranked[:V]); print(V, 100 * np.mean([w not in vs for w in test]))
print("hapax", n1, "train types", len(ranked))
