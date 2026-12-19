"""Chapter 2: the three-sentence toy corpus, as bigram tables.

Corpus:  the cat sat on the mat / the dog sat on the log / the cat saw the dog
Produces ch02_toy.pdf: (a) maximum-likelihood bigram probabilities p(next | prev);
(b) the same after add-one (Laplace) smoothing. Rows are histories, columns are
next words; each row sums to one.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="7B241C")
corpus = ["the cat sat on the mat", "the dog sat on the log", "the cat saw the dog"]
rows = ["<s>", "the", "cat", "dog", "sat", "saw", "on", "mat", "log"]
cols = ["the", "cat", "dog", "sat", "saw", "on", "mat", "log", "</s>"]
C = np.zeros((len(rows), len(cols)))
for s in corpus:
    t = ["<s>"] + s.split() + ["</s>"]
    for a, b in zip(t, t[1:]):
        C[rows.index(a), cols.index(b)] += 1
mle = C / C.sum(1, keepdims=True)
add1 = (C + 1) / (C.sum(1, keepdims=True) + len(cols))


def prob(P, sent):
    t = ["<s>"] + sent.split() + ["</s>"]
    return np.prod([P[rows.index(a), cols.index(b)] for a, b in zip(t, t[1:])]), len(t) - 1


for sent in ["the dog sat on the mat", "the dog saw the cat"]:
    for name, P in [("mle", mle), ("add1", add1)]:
        p, N = prob(P, sent)
        fr = Fraction(p).limit_denominator(10**7)
        print(f"{sent!r:28s} {name:5s} p={p:.3e} ({fr}) perplexity={p ** (-1 / N) if p > 0 else np.inf:.3f}")

fig, axes = lm.figure("wide", aspect=0.47, ncols=2)
fig.subplots_adjust(wspace=0.32)
labels = ["(a) maximum likelihood", "(b) add-one smoothing"]
cm = lm.cmap()
for ax, P, lab in zip(axes, [mle, add1], labels):
    ax.imshow(P, cmap=cm, vmin=0, vmax=1, aspect="equal")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = P[i, j]
            if v == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=7, color="#C9CCD1")
                continue
            fr = Fraction(v).limit_denominator(100)
            txt = "1" if fr == 1 else f"{fr.numerator}/{fr.denominator}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else lm.INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(lab, loc="left")
    ax.set_xlabel("next word $w_t$", fontsize=8)
axes[0].set_ylabel("previous word $w_{t-1}$", fontsize=8)
# highlight the cell that ruins "the dog saw the cat"
for ax in axes:
    ax.add_patch(plt.Rectangle((cols.index("saw") - 0.5, rows.index("dog") - 0.5), 1, 1,
                               fill=False, ec=lm.CORAL, lw=1.4))
lm.save(fig, __file__, "ch02_toy")
