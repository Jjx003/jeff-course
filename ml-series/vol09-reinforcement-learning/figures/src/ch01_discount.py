"""Chapter 1: discounting.
ch01_discount - weight gamma^k given to a reward k steps in the future, for
                three discount factors; the area under each curve is
                1/(1-gamma), and gamma^k has fallen to about 1/e at
                k = 1/(1-gamma).
ch01_patience - a small reward now (+1) vs a big reward later (+10 after k
                steps): which one a discounted agent prefers depends on gamma.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT

# ---------------------------------------------------------- weights
fig, ax = lm.figure("text", aspect=0.5)
k = np.arange(0, 141)
for g, col, lx, ly, tip in [(0.5, lm.CORAL, 22, 0.56, (1.6, 0.33)), (0.9, lm.GOLD, 34, 0.30, (14, 0.23)), (0.99, ACC, 108, 0.47, None)]:
    w = g ** k
    ax.fill_between(k, 0, w, color=col, alpha=0.13, lw=0, step=None)
    ax.plot(k, w, color=col, lw=1.6)
    h = 1 / (1 - g)
    ax.plot([h], [g ** h], "o", color=col, ms=4, zorder=5)
    txt = rf"$\gamma={g}$" + "\n" + rf"area $=\frac{{1}}{{1-\gamma}}={h:.0f}$"
    if tip is None:
        ax.text(lx, ly, txt, color=col, fontsize=8, ha="left", va="center")
    else:
        lm.annotate(ax, txt, xy=tip, xytext=(lx, ly), color=col, va="center")
    print(g, "gamma^h at h=1/(1-g):", round(g ** h, 3), "sum:", round(w.sum() + g ** 141 / (1 - g), 3))
lm.annotate(ax, r"dots: $k=\frac{1}{1-\gamma}$, where $\gamma^k\approx e^{-1}$",
            xy=(100, 0.99 ** 100), xytext=(40, 0.78), color=lm.INK)
ax.set_xlim(0, 140); ax.set_ylim(0, 1.05)
ax.set_xlabel("steps into the future, $k$")
ax.set_ylabel(r"weight $\gamma^k$ on $R_{t+k+1}$")
lm.save(fig, __file__, "ch01_discount")

# ---------------------------------------------------------- patience
fig, ax = lm.figure("text", aspect=0.5)
g = np.linspace(0, 1, 501)
ax.axhline(1, color=lm.GRAY, lw=1.4)
ax.text(0.02, 1.25, "A: $+1$ right now", color=lm.GRAY, fontsize=8, va="bottom")
for kk, col in [(5, lm.CORAL), (20, lm.GOLD), (50, ACC)]:
    v = 10 * g ** kk
    ax.plot(g, v, color=col, lw=1.6)
    gs = 10 ** (-1 / kk)
    ax.plot([gs], [1], "o", color=col, ms=4, zorder=5)
    ax.plot([gs, gs], [0, 1], color=col, lw=0.7, ls=":")
    ax.text(gs, -0.25, f"{gs:.2f}", color=col, fontsize=7.5, ha="center", va="top")
    if kk < 50:
        gy = 0.25 ** (1 / kk)
        ax.text(gy - 0.012, 2.5, f"$k={kk}$", color=col, fontsize=8, ha="right", va="center")
    else:
        lm.annotate(ax, f"$k={kk}$", xy=(0.25 ** (1 / kk) + 0.003, 2.5), xytext=(0.72, 6.6), color=col)
    print(kk, "crossover gamma", round(gs, 4))
ax.set_xlim(0, 1.0); ax.set_ylim(0, 10.5)
ax.set_xticks([0, 0.2, 0.4])
ax.set_xlabel(r"discount factor $\gamma$", labelpad=9)
ax.set_ylabel("discounted value of the option")
ax.text(0.02, 9.0, r"B: $+10$ after $k$ steps, worth $10\gamma^k$", color=lm.INK, fontsize=8, va="center")
lm.save(fig, __file__, "ch01_patience")
