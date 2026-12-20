"""Ch 8: what contamination does to a score, and how a time split reveals it.

(a) The mixture model: a fraction c of test items were seen in training and
are answered with accuracy a_s = 0.95; the rest with the model's true
accuracy a. Observed score = (1 - c) a + c a_s, for a = 0.4, 0.6, 0.8.
The dot is the worked example (a = 0.6, c = 0.2 -> 0.67).
(b) A synthetic time-split benchmark (seeded simulation): 40 new problems
released each month for 24 months; the model's training data end after
month 14. Every problem has a true solve probability p ~ Beta(1.8, 2.2)
(mean 0.45). Of the problems released before the cutoff, 30% had appeared
online with solutions and are solved with probability 0.95. Dots: monthly
accuracy with 95% binomial error bars; lines: pooled accuracy before and
after the cutoff.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2,
                          gridspec_kw=dict(wspace=0.30, width_ratios=[1, 1.25]))
c = np.linspace(0, 1, 100); As = 0.95
for a, col, y in [(0.4, lm.PURPLE, 0.36), (0.6, lm.ACCENT, 0.56), (0.8, lm.GREEN, 0.76)]:
    a1.plot(c, (1 - c) * a + c * As, color=col, lw=1.8)
    ang = np.degrees(np.arctan(As - a))
    a1.text(0.34, a + 0.34 * (As - a) - 0.014, "true accuracy %.1f" % a, color=col, fontsize=7.4,
            va="top", rotation=ang, rotation_mode="anchor", transform_rotates_text=True)
a1.axhline(As, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
a1.text(0.98, As + 0.012, "memorised items: 0.95", color=lm.GRAY, fontsize=7.2, ha="right")
x0, y0 = 0.2, 0.8 * 0.6 + 0.2 * 0.95
a1.plot([x0, x0], [0.6, y0], color=lm.CORAL, lw=1.0)
a1.plot(x0, y0, "o", ms=4.5, color=lm.CORAL, mec="white", mew=0.7, zorder=4)
lm.annotate(a1, "+%.0f points" % (100 * (y0 - 0.6)), xy=(x0, 0.635), xytext=(0.33, 0.47), color=lm.CORAL)
a1.set_xlim(0, 1); a1.set_ylim(0.3, 1.0)
a1.set_xlabel("fraction of test items seen in training, $c$")
a1.set_ylabel("observed score")
a1.set_title("(a) contamination inflates the score", loc="left", fontsize=8.5)

rng = np.random.default_rng(11)
months = np.arange(1, 25); cut = 14; per = 40
acc, lo, hi, allc = [], [], [], []
for m in months:
    p = rng.beta(1.8, 2.2, per)
    if m <= cut:
        leak = rng.random(per) < 0.30
        p = np.where(leak, 0.95, p)
    s = rng.random(per) < p
    allc.append(s)
    k = s.mean(); acc.append(k)
    se = np.sqrt(k * (1 - k) / per)
    lo.append(k - 1.96 * se); hi.append(k + 1.96 * se)
acc = np.array(acc)
pre = np.concatenate(allc[:cut]).mean(); post = np.concatenate(allc[cut:]).mean()
print("pre %.3f post %.3f" % (pre, post))
a2.axvspan(cut + 0.5, 24.8, color=lm.GOLD, alpha=0.10, lw=0)
a2.text(cut + 1, 0.93, "released after the\ntraining cutoff", fontsize=7.4, color=lm.WARN, va="top")
a2.vlines(months, lo, hi, color="#BBBBBB", lw=0.9)
a2.plot(months, acc, "o", ms=4, color=lm.ACCENT, mec="white", mew=0.6, zorder=4)
a2.plot([0.5, cut + 0.5], [pre, pre], color=lm.CORAL, lw=1.6)
a2.plot([cut + 0.5, 24.8], [post, post], color=lm.CORAL, lw=1.6)
lm.annotate(a2, "pooled before: %.2f" % pre, xy=(4.5, pre), xytext=(1.2, 0.2), color=lm.CORAL)
lm.annotate(a2, "pooled after: %.2f" % post, xy=(22.5, post), xytext=(16.2, 0.74), color=lm.CORAL)
a2.set_xlim(0.5, 24.8); a2.set_ylim(0.1, 1.0)
a2.set_xlabel("month the problem was released")
a2.set_ylabel("accuracy")
a2.set_title("(b) a time-split benchmark (synthetic)", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_contam")
