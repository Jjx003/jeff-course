"""Ch 8: spotting contamination from a model's own loss (membership inference).

Everything here is synthetic. A corpus of template-generated arithmetic word
problems (1-3 random sentences, numbers of 1-4 digits, so items differ in how
predictable their text is) trains two
character-level n-gram language models (orders 1-6, interpolated):
  * the "target" model: 6,000 background problems + 150 of the 300 test items
    (the contaminated half), each included once;
  * a "reference" model: the same 6,000 background problems only.
For every test item we compute the per-character negative log-likelihood
(bits/char) under both. Raw score: target loss. Calibrated score: target loss
minus reference loss.
(a) target vs reference loss per test item, seen vs unseen.
(b) ROC curves for flagging seen items with each score, with AUCs.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from collections import defaultdict
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(3)
names = ("Ava Ben Cleo Dev Ema Finn Gus Hana Ivo Jade Kai Lena Milo Nia Omar Pia Quinn "
         "Rosa Sam Tia Uma Vik Wren Xavi Yara Zed Alma Bram Cyra Dario").split()
objs = ("apples pencils marbles stickers cookies books shells coins stamps cards "
        "beads lemons buttons ribbons cupcakes kites").split()


def num():
    d = rng.integers(1, 5)                 # 1 to 4 digits: varies predictability
    return str(rng.integers(10 ** (d - 1), 10 ** d))


SENT = ["{n} has {a} {o}.", "{n} buys {a} more {o} at the shop.",
        "{n} gives {a} {o} to a friend.", "Each box holds {a} {o}.",
        "A train travels {a} km in {b} hours.", "{n} reads {a} pages each day.",
        "The price of one ticket is {a} dollars.", "{n} saves {a} dollars a week for {b} weeks.",
        "There are {a} rows of {b} chairs in the hall.", "{n} walks {a} metres, then {b} more."]
ASK = ["How many {o} are left?", "What is the total?", "How much is that altogether?",
       "What is the average per day?", "How many does {n} have now?"]


def problem():
    k = rng.integers(1, 4)
    nm, ob = rng.choice(names), rng.choice(objs)
    parts = [SENT[i].format(n=nm, o=ob, a=num(), b=num())
             for i in rng.choice(len(SENT), k, replace=False)]
    return " ".join(parts + [rng.choice(ASK).format(n=nm, o=ob)])


ORDER = 6
LAM = np.array([0.02, 0.05, 0.08, 0.15, 0.25, 0.45])  # weights for orders 1..6


class NGram:
    def __init__(self, texts):
        self.c = [defaultdict(lambda: defaultdict(int)) for _ in range(ORDER)]
        for t in texts:
            s = "\x02" * (ORDER - 1) + t + "\x03"
            for i in range(ORDER - 1, len(s)):
                for o in range(ORDER):
                    self.c[o][s[i - o:i]][s[i]] += 1
        self.V = 100

    def bits_per_char(self, t):
        s = "\x02" * (ORDER - 1) + t + "\x03"
        tot = 0.0
        for i in range(ORDER - 1, len(s)):
            p = 0.0
            for o in range(ORDER):
                d = self.c[o].get(s[i - o:i])
                if o == 0:
                    n = sum(d.values()); p += LAM[0] * (d.get(s[i], 0) + 1) / (n + self.V)
                elif d:
                    n = sum(d.values()); p += LAM[o] * d.get(s[i], 0) / n
                else:
                    p += LAM[o] * (1.0 / self.V)
            tot -= np.log2(p)
        return tot / (len(s) - ORDER + 1)


background = [problem() for _ in range(6000)]
test = [problem() for _ in range(300)]
seen = np.zeros(300, bool); seen[rng.permutation(300)[:150]] = True
target = NGram(background + [t for t, s in zip(test, seen) if s])
ref = NGram(background)
lt = np.array([target.bits_per_char(t) for t in test])
lr = np.array([ref.bits_per_char(t) for t in test])


def roc(score):  # lower score = flagged as seen
    thr = np.sort(score)
    tpr = [(score[seen] <= t).mean() for t in thr]
    fpr = [(score[~seen] <= t).mean() for t in thr]
    auc = (score[seen][:, None] < score[~seen][None, :]).mean()
    return np.r_[0, fpr], np.r_[0, tpr], auc


f1, t1, auc1 = roc(lt)
f2, t2, auc2 = roc(lt - lr)
print("AUC raw %.3f calibrated %.3f" % (auc1, auc2))

fig, (a1, a2) = lm.figure("wide", aspect=0.42, ncols=2, gridspec_kw=dict(wspace=0.32))
lo, hi = 0.4, max(lr.max(), lt.max()) * 1.04
a1.plot([lo, hi], [lo, hi], color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
a1.scatter(lr[~seen], lt[~seen], s=9, color=lm.ACCENT, alpha=0.75, lw=0)
a1.scatter(lr[seen], lt[seen], s=9, color=lm.CORAL, alpha=0.75, lw=0)
a1.text(0.04, 0.95, "unseen test items:\nnear the diagonal", transform=a1.transAxes,
        color=lm.ACCENT, fontsize=7.5, va="top")
a1.text(0.97, 0.05, "seen in training:\nbelow it", transform=a1.transAxes,
        color=lm.CORAL, fontsize=7.5, ha="right")
a1.set_xlim(lo, hi); a1.set_ylim(lo, hi)
a1.set_xlabel("reference model loss (bits/char)")
a1.set_ylabel("target model loss (bits/char)")
a1.set_title("(a) each dot is one test item", loc="left", fontsize=8.5)

a2.plot([0, 1], [0, 1], color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
a2.plot(f1, t1, color=lm.GOLD, lw=1.8)
a2.plot(f2, t2, color=lm.CORAL, lw=1.8)
i1 = np.searchsorted(f1, 0.45); i2 = np.searchsorted(f2, 0.06)
lm.annotate(a2, "raw loss\nAUC = %.2f" % auc1, xy=(f1[i1], t1[i1]), xytext=(0.62, 0.38), color=lm.WARN)
lm.annotate(a2, "loss minus\nreference loss\nAUC = %.2f" % auc2, xy=(f2[i2], t2[i2]),
            xytext=(0.30, 0.10), color=lm.CORAL)
a2.set_xlim(0, 1); a2.set_ylim(0, 1.02)
a2.set_xlabel("false-alarm rate (unseen flagged)")
a2.set_ylabel("detection rate (seen flagged)")
a2.set_title("(b) flagging contaminated items", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_membership")
