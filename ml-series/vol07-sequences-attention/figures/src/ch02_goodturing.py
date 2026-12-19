"""Chapter 2: how often does a bigram seen r times turn up again?

Splits the Opticks training sentences into two halves A and B (alternate
sentences). For every bigram count r in half A we measure the average count, in
half B, of the bigrams that had count r in A (the held-out estimate of Church &
Gale), and compare it with the Good-Turing estimate r* = (r+1) N_{r+1} / N_r
computed from A alone.

Produces ch02_goodturing.pdf: (a) count of counts N_r; (b) held-out and
Good-Turing adjusted counts against r, with the lines r and r - 0.8.
"""
import sys, pathlib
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


def bigrams(S):
    c = Counter()
    for s in S:
        t = [BOS] + s + [EOS]
        c.update(zip(t, t[1:]))
    return c


A, B = bigrams(tr[0::2]), bigrams(tr[1::2])
Nr = Counter(A.values())
N0 = (len(V) + 1) * len(V) - len(A)      # possible bigrams (history may be <s>) never seen in A
rs = np.arange(0, 9)
held, gt = [], []
for r in rs:
    if r == 0:
        held.append(sum(v for g, v in B.items() if g not in A) / N0)
        gt.append(Nr[1] / N0)
    else:
        held.append(np.mean([B[g] for g, v in A.items() if v == r]))
        gt.append((r + 1) * Nr[r + 1] / Nr[r])
held, gt = np.array(held), np.array(gt)
print("tokens A, B:", sum(A.values()), sum(B.values()))
print("N_r:", [N0] + [Nr[r] for r in range(1, 10)])
for r in rs:
    print(r, round(held[r], 4), round(gt[r], 4), "discount", round(r - held[r], 3))
print("mean discount r=2..5:", np.mean(rs[2:6] - held[2:6]))

fig, (a1, a2) = lm.figure("wide", aspect=0.42, ncols=2, gridspec_kw={"width_ratios": [1, 1.25]})
fig.subplots_adjust(wspace=0.32)
r1 = np.arange(1, 11)
a1.bar(r1, [Nr[r] for r in r1], color=lm.ACCENT, alpha=0.85, width=0.7)
a1.set_yscale("log")
a1.set_xticks(r1)
a1.set_xlabel("count $r$ in half A")
a1.set_ylabel("number of bigram types, $N_r$")
a1.set_title("(a) count of counts", loc="left")
for r in (1, 2, 3):
    a1.text(r, Nr[r] * 1.25, f"{Nr[r]:,}", ha="center", fontsize=7, color=lm.ACCENT)
a1.text(5.5, 3.0e3, f"plus {N0/1e6:.1f} million\npossible bigrams\nwith $r=0$", fontsize=7.5,
        color=lm.GRAY, ha="center")
a1.set_ylim(20, 3e4)

x = np.linspace(0, 8.3, 50)
a2.plot(x, x, color=lm.GRAY, lw=1, ls=":")
a2.text(8.4, 8.3, "$r$", color=lm.GRAY, fontsize=8, va="center")
a2.plot(x[x >= 1], x[x >= 1] - 0.8, color=lm.GOLD, lw=1.2, ls="--")
a2.text(8.4, 7.5, "$r-0.8$", color=lm.WARN, fontsize=8, va="center")
a2.plot(rs, held, "o", color=lm.ACCENT, ms=5, zorder=3)
a2.plot(rs, gt, "D", mfc="white", mec=lm.BLUE, mew=1.2, ms=4.5, zorder=4)
a2.set_xlabel("count $r$ in half A")
a2.set_ylabel("average count in half B")
a2.set_title("(b) seen $r$ times, expect fewer next time", loc="left")
a2.set_xticks(rs)
a2.set_xlim(-0.3, 9.3)
a2.set_ylim(-0.3, 8.6)
a2.legend(handles=[a2.lines[-2], a2.lines[-1]], labels=["held-out (measured on B)", "Good–Turing $r^*$ (from A only)"],
          loc="upper left", fontsize=7.5, handletextpad=0.3)
lm.annotate(a2, f"unseen in A: {held[0]:.4f}\n(Good–Turing: {gt[0]:.4f})", (0, held[0]), (0.1, 5.0), color=lm.ACCENT)
lm.annotate(a2, f"seen once: {held[1]:.2f}", (1, held[1]), (2.2, 0.15), color=lm.ACCENT)
lm.save(fig, __file__, "ch02_goodturing")
