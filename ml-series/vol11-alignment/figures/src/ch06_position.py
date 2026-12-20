"""Ch 6: position bias in an AI judge, and averaging over both orders.

A simple model of a biased judge: when y1 is shown first, its log-odds of
answering "A" (= y1) is Delta + b, where Delta is the judge's real preference
for y1 over y2 (in logits) and b > 0 is a bias towards whatever comes first.
Shown in the swapped order, its log-odds of preferring y1 (now "B") is
Delta - b. Here b = 1.5.
(a) P(judge picks y1) in each order vs Delta; shaded: |Delta| < b, where the
judge picks the first-shown response in BOTH orders (self-contradiction).
(b) Two ways of combining the orders: averaging the probabilities, and
averaging the log-odds, vs the unbiased preference sigma(Delta). The dot is
the worked example (Delta = 1).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
b = 1.5
D = np.linspace(-5, 5, 400)
fig, (a1, a2) = lm.figure("wide", aspect=0.38, ncols=2, gridspec_kw=dict(wspace=0.3))

a1.axvspan(-b, b, color=lm.GOLD, alpha=0.13, lw=0)
a1.text(0.72, 0.035, "contradicts\nitself", ha="center", fontsize=7.3, color=lm.WARN)
a1.plot(D, sig(D), color=lm.INK, lw=0.9, ls=(0, (3, 2)))
a1.plot(D, sig(D + b), color=lm.CORAL, lw=1.8)
a1.plot(D, sig(D - b), color=lm.PURPLE, lw=1.8)
a1.text(-4.85, 0.6, "$y_1$ shown first", color=lm.CORAL, fontsize=7.5)
a1.text(1.45, 0.3, "$y_1$ shown\nsecond", color=lm.PURPLE, fontsize=7.5)
lm.annotate(a1, "no bias,\n$\\sigma(\\Delta)$", xy=(-2.3, sig(-2.3)), xytext=(-4.9, 0.3))
a1.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
a1.set_xlim(-5, 5); a1.set_ylim(0, 1)
a1.set_xlabel("judge's real preference $\\Delta$ for $y_1$ (log-odds)")
a1.set_ylabel("P(judge picks $y_1$)")
a1.set_title("(a) the verdict depends on the order", loc="left", fontsize=8.5)

t = sig(D)
pa = 0.5 * (sig(D + b) + sig(D - b))
a2.plot([0, 1], [0, 1], color=lm.ACCENT, lw=1.8)
a2.plot(t, pa, color=lm.GOLD, lw=1.8)
a2.text(0.33, 0.1, "average the\nlog-odds: exact", color=lm.ACCENT, fontsize=7.5)
a2.text(0.03, 0.97, "average the probabilities:\nright side of $\\frac{1}{2}$, but too timid",
        color=lm.WARN, fontsize=7.5, va="top")
x0 = sig(1.0); y0 = 0.5 * (sig(2.5) + sig(-0.5))
a2.plot([x0, x0], [y0, x0], color=lm.INK, lw=0.6)
a2.plot(x0, y0, "o", ms=4.5, color=lm.GOLD, mec="white", mew=0.7, zorder=4)
a2.plot(x0, x0, "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
lm.annotate(a2, "%.2f vs %.2f" % (y0, x0), xy=(x0, y0), xytext=(0.78, 0.16))
a2.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
a2.axvline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
a2.set_xlim(0, 1); a2.set_ylim(0, 1)
a2.set_xlabel("unbiased preference $\\sigma(\\Delta)$")
a2.set_ylabel("combined estimate")
a2.set_title("(b) combining both orders", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_position")
