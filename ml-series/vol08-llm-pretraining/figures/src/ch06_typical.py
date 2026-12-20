"""Chapter 6: the most probable sequence is not a typical one.

100 flips of a coin with P(heads) = 0.6.  For each number of heads h:
  - probability of any ONE particular sequence with h heads: 0.6^h 0.4^(100-h)
  - number of such sequences: C(100, h)
  - total probability of seeing h heads: the product (binomial).
All exact (log-space arithmetic).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
n, q = 100, 0.6
h = np.arange(n + 1)
log_one = h * np.log10(q) + (n - h) * np.log10(1 - q)
log_cnt = (gammaln(n + 1) - gammaln(h + 1) - gammaln(n - h + 1)) / np.log(10)
log_tot = log_one + log_cnt
print("all heads:", 10 ** log_one[-1], " P(60 heads):", 10 ** log_tot[60],
      " one seq with 60:", 10 ** log_one[60], " P(100 heads)", 10 ** log_tot[100])
print("P(55..65)", (10 ** log_tot[55:66]).sum())

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15),
                        gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.42))
ax = axs[0]
ax.plot(h, log_one, color=lm.CORAL)
ax.plot(h, log_cnt, color=lm.BLUE)
ax.plot(h, log_tot, color=A, lw=2.2)
ax.text(2, -44, "one particular\nsequence", color=lm.CORAL, fontsize=7, va="top")
ax.text(50, 18, "how many\nsequences", color=lm.BLUE, fontsize=7, ha="center", va="top")
ax.text(66, -12, "their total\nprobability", color=A, fontsize=7, va="top")
ax.plot(100, log_one[-1], "o", color=lm.CORAL, ms=3.5)
ARR = dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2, shrinkB=3,
           connectionstyle="arc3,rad=0.15")
ax.annotate("all heads: the single\nmost probable sequence", (100, log_one[-1]), (47, -58),
            color=lm.CORAL, fontsize=7, arrowprops=ARR)
ax.set_xlim(0, 103)
ax.set_ylim(-62, 35)
ax.set_xlabel("number of heads in 100 flips", labelpad=1)
ax.set_ylabel(r"$\log_{10}$ of the quantity", labelpad=2)
ax.set_title("(a) probability vs. count", fontsize=8.5, loc="left")

ax = axs[1]
pt = 10 ** log_tot
ax.bar(h, pt, color=A, width=0.85)
ax.set_xlim(30, 103)
ax.set_ylim(0, 0.095)
ax.plot(100, pt[-1], "o", color=lm.CORAL, ms=3.5, clip_on=False)
ax.annotate("all heads\n($6.5\\times10^{-23}$)", (100, 0.001), (80, 0.05), color=lm.CORAL,
            fontsize=7, arrowprops=ARR)
ax.set_xlabel("number of heads", labelpad=1)
ax.set_ylabel("probability", labelpad=2)
ax.set_title("(b) what you will see", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_typical")
