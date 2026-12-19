"""Chapter 2: why counting runs out of data.

Produces ch02_sparsity.pdf:
 (a) Zipf's law: rank-frequency plot of the words of Opticks (log-log).
 (b) Share of the n-grams in the test text that never occur in the training
     text, as the training text grows from 5% to 100% of its full size.
Raw words (no <unk> mapping) are used throughout.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter
import numpy as np
import lmstyle as lm
from ch02_corpus import split, sentences

lm.setup(accent="7B241C")
S = sentences()
allc = Counter(w for s in S for w in s)
freq = np.array(sorted(allc.values(), reverse=True))
ranks = np.arange(1, len(freq) + 1)
words_by_rank = [w for w, _ in allc.most_common()]
hapax = sum(1 for v in allc.values() if v == 1)
print("tokens", freq.sum(), "types", len(freq), "hapax", hapax, f"({hapax/len(freq):.1%} of types)")
print("top 10", allc.most_common(10))
print("share of tokens from top 100 types", freq[:100].sum() / freq.sum())

tr, va, te = split()


def grams(sents, n):
    out = []
    for s in sents:
        t = ["<s>"] * (n - 1) + s + ["</s>"]
        out += [tuple(t[i - n + 1:i + 1]) for i in range(n - 1, len(t))]
    return out


fracs = np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
test_g = {n: grams(te, n) for n in (1, 2, 3, 4)}
unseen = {n: [] for n in test_g}
for f in fracs:
    part = tr[: int(round(f * len(tr)))]
    for n in test_g:
        seen = set(grams(part, n))
        unseen[n].append(np.mean([g not in seen for g in test_g[n]]))
for n in unseen:
    print(n, [round(u, 3) for u in unseen[n]])
ntok = sum(map(len, tr))

fig, (a1, a2) = lm.figure("wide", aspect=0.42, ncols=2)
fig.subplots_adjust(wspace=0.33)
a1.loglog(ranks, freq, ".", ms=2.2, color=lm.ACCENT, alpha=0.7)
ref = freq[0] / ranks
a1.loglog(ranks, ref, color=lm.GRAY, lw=1, ls="--")
a1.text(30, 22, r"$\propto 1/\mathrm{rank}$", color=lm.GRAY, fontsize=8)
for r in (1, 10, 100, 1000):
    w = words_by_rank[r - 1]
    a1.annotate(f"{w}", (r, freq[r - 1]), xytext=(5, 4), textcoords="offset points", fontsize=7.5,
                color=lm.INK)
a1.axhline(1, color=lm.CORAL, lw=0.8, alpha=0.5)
a1.text(1.2, 1.35, f"{hapax:,} words ({hapax/len(freq):.0%} of all\ndistinct words) occur only once",
        fontsize=7.5, color=lm.CORAL, va="bottom")
a1.set_xlabel("rank of word (1 = most common)")
a1.set_ylabel("number of occurrences")
a1.set_title("(a) Zipf's law in Opticks", loc="left")
a1.set_ylim(0.6, 2e4)

cols = {1: lm.GRAY, 2: lm.BLUE, 3: lm.PURPLE, 4: lm.ACCENT}
names = {1: "single words", 2: "bigrams", 3: "trigrams", 4: "4-grams"}
x = fracs * ntok / 1000
for n in (1, 2, 3, 4):
    a2.plot(x, 100 * np.array(unseen[n]), "-o", ms=3, color=cols[n])
    a2.text(x[-1] + 2, 100 * unseen[n][-1], names[n], color=cols[n], va="center", fontsize=8)
a2.set_ylim(0, 100)
a2.set_xlim(0, x[-1] * 1.32)
a2.set_xlabel("training text (thousands of words)")
a2.set_ylabel("test $n$-grams never seen in training (%)")
a2.set_title("(b) more data helps, slowly", loc="left")
lm.save(fig, __file__, "ch02_sparsity")
