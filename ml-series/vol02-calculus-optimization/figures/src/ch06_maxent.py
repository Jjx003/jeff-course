"""Maximum-entropy distributions for a die with a prescribed average."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from ch06_common import lm

k = np.arange(1, 7)
def dist(b):
    w = np.exp(b * k); return w / w.sum()

means = [2.0, 3.5, 4.5, 5.5]
fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.75), sharey=True)
for ax, m in zip(axes, means):
    b = brentq(lambda b: dist(b) @ k - m, -20, 20)
    p = dist(b)
    H = -(p * np.log(p)).sum()
    print(m, round(b, 4), np.round(p, 4), round(H, 4))
    ax.bar(k, p, width=0.7, color=lm.ACCENT, alpha=0.85)
    kk = np.linspace(0.6, 6.4, 100)
    ax.plot(kk, np.exp(b * kk) / np.exp(b * k).sum(), color=lm.CORAL, lw=1.0, ls="--")
    ax.axvline(m, color=lm.GOLD, lw=1.2)
    ax.set_xticks(k); ax.set_ylim(0, 0.72)
    ax.set_title(f"average ${m:g}$", fontsize=8.5, loc="left")
    ax.text(6.5 if m < 3 else 0.5, 0.66, f"$\\beta={b:.2f}$\n$H={H:.2f}$", fontsize=7.3, va="top", ha="right" if m < 3 else "left")
    ax.set_xlabel("face $k$", fontsize=8)
axes[0].set_ylabel("$p_k$")
fig.subplots_adjust(wspace=0.1)
lm.save(fig, __file__, "ch06_maxent")
