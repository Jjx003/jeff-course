"""Chapter 2: perplexity as an effective number of equally likely choices.

Produces
  ch02_perplexity.pdf  (a) a fair die, perplexity 6; (b) a loaded 20-sided die
                       whose probabilities fall off geometrically, tuned so that
                       its perplexity is also 6.
  ch02_surprisal.pdf   per-word surprisal (bits) of one test sentence from
                       Opticks under a unigram model and an interpolated
                       Kneser-Ney trigram model trained on the rest of the book.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import brentq
import lmstyle as lm
from ch02_corpus import split, vocab, unkify, NGramLM, BOS, EOS

lm.setup(accent="7B241C")


def ppl(p):
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


K = 20


def loaded(r):
    p = r ** np.arange(K)
    return p / p.sum()


r = brentq(lambda r: ppl(loaded(r)) - 6, 0.3, 0.99)
pL = loaded(r)
print("ratio", r, "ppl", ppl(pL), "top prob", pL[0], "entropy bits", math.log2(ppl(pL)))

fig, (a1, a2) = lm.figure("text", aspect=0.42, ncols=2, gridspec_kw={"width_ratios": [1, 2.1]})
fig.subplots_adjust(wspace=0.18)
a1.bar(np.arange(1, 7), np.full(6, 1 / 6), color=lm.ACCENT, width=0.7)
a1.set_xticks(range(1, 7))
a1.set_ylim(0, 0.36)
a1.set_ylabel("probability")
a1.set_title("(a) fair die", loc="left")
a1.text(3.5, 0.24, "perplexity 6", ha="center", fontsize=8.5, color=lm.ACCENT)
a2.bar(np.arange(1, K + 1), pL, color=lm.CORAL, width=0.7)
a2.set_xticks([1, 5, 10, 15, 20])
a2.set_ylim(0, 0.36)
a2.set_yticklabels([])
a2.set_title("(b) loaded 20-sided die", loc="left")
a2.text(11, 0.24, f"perplexity 6 too:\nas uncertain as a fair\nchoice among 6 faces", ha="center",
        fontsize=8.5, color=lm.CORAL, va="center")
a2.set_xlabel("face")
a1.set_xlabel("face")
lm.save(fig, __file__, "ch02_perplexity")

# ---------------- surprisal strip ----------------
tr, va, te = split()
V = vocab(tr)
tr, te = unkify(tr, V), unkify(te, V)
sent = "but the yellow and red were much fainter than the blue and violet".split()
assert sent in te
uni = NGramLM(1, tr, V, "mle")
tri = NGramLM(3, tr, V, "kn", 0.85)
toks = sent + [EOS]
hist = [BOS, BOS] + sent
bu = np.array([-math.log2(uni.prob(w, [])) for w in toks])
bt = np.array([-math.log2(tri.prob(w, hist[i:i + 2])) for i, w in enumerate(toks)])
for w, a, b in zip(toks, bu, bt):
    print(f"{w:10s} {a:6.2f} {b:6.2f}")
print("mean bits", bu.mean(), bt.mean(), "ppl", 2 ** bu.mean(), 2 ** bt.mean())

fig, ax = lm.figure("wide", aspect=0.36)
x = np.arange(len(toks))
ax.bar(x - 0.19, bu, width=0.36, color=lm.GRAY, alpha=0.75, label="unigram")
ax.bar(x + 0.19, bt, width=0.36, color=lm.ACCENT, label="trigram (Kneser–Ney)")
ax.axhline(bu.mean(), color=lm.GRAY, lw=1, ls="--")
ax.axhline(bt.mean(), color=lm.ACCENT, lw=1, ls="--")
ax.text(len(toks) - 0.45, 18.4,
        f"unigram: average {bu.mean():.1f} bits (dashed line), perplexity $2^{{{bu.mean():.1f}}}\\approx{2**bu.mean():.0f}$",
        ha="right", fontsize=7.8, color=lm.GRAY)
ax.text(len(toks) - 0.45, 16.9,
        f"trigram: average {bt.mean():.1f} bits, perplexity $2^{{{bt.mean():.1f}}}\\approx{2**bt.mean():.0f}$",
        ha="right", fontsize=7.8, color=lm.ACCENT)
ax.set_xticks(x)
ax.set_xticklabels([w.replace("</s>", "(end)") for w in toks], fontsize=8.5, style="italic")
ax.tick_params(axis="x", length=0)
ax.set_ylabel("surprisal  $-\\log_2 p$  (bits)")
ax.set_xlim(-0.6, len(toks) - 0.4)
ax.legend(loc="upper left", fontsize=7.8, ncol=2)
ax.set_ylim(0, 19.5)
ax.set_yticks([0, 5, 10, 15])
lm.save(fig, __file__, "ch02_surprisal")
