"""Chapter 3: what a power law looks like.
Figure ch03_powerlaw:
  (a) a power law and an exponential on ordinary axes,
  (b) the same two curves on log-log axes, with the 'every doubling
      multiplies by 2^-alpha' staircase,
  (c) a power law plus a constant floor: curved on log-log axes until the
      floor is subtracted.
All curves are exact functions; nothing is fitted.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
al = 0.5
fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05),
                        gridspec_kw=dict(wspace=0.42))
x = np.linspace(1, 64, 400)
pw = x ** -al
ex = np.exp(-(x - 1) / 2)                      # equals 1 at x=1
ax = axs[0]
ax.plot(x, pw, color=A, lw=1.8)
ax.plot(x, ex, color=lm.GOLD, lw=1.8)
ax.text(30, 0.24, "power law $x^{-1/2}$", color=A, fontsize=7.5)
ax.text(8, 0.5, "exponential\n$e^{-(x-1)/2}$", color=lm.WARN, fontsize=7.5)
ax.set_xlim(0, 64); ax.set_ylim(0, 1.05)
ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=1)
ax.set_title("(a) ordinary axes", fontsize=8.5, loc="left")

ax = axs[1]
xl = np.logspace(0, np.log10(256), 400)
ax.loglog(xl, xl ** -al, color=A, lw=1.8)
ax.loglog(xl, np.exp(-(xl - 1) / 2), color=lm.GOLD, lw=1.8)
# doubling staircase
for k in range(0, 8):
    x0, x1 = 2 ** k, 2 ** (k + 1)
    ax.plot([x0, x1, x1], [x0 ** -al, x0 ** -al, x1 ** -al], color=lm.CORAL, lw=0.9)
ax.annotate("each doubling of $x$:\n$y$ shrinks by\n$2^{-1/2}\\approx 0.71$",
            xy=(48, 32 ** -al), xytext=(19, 0.0068), fontsize=7.3, color=lm.CORAL,
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkA=2,
                            shrinkB=3, connectionstyle="arc3,rad=0.15"))
ax.set_ylim(5e-3, 1.6)
ax.set_xlabel("$x$ (log scale)", labelpad=1); ax.set_ylabel("$y$ (log scale)", labelpad=1)
ax.text(1.1, 0.0068, "exponential\nplunges", color=lm.WARN, fontsize=7.5)
ax.set_title("(b) log–log axes", fontsize=8.5, loc="left")

ax = axs[2]
E = 0.2
xl = np.logspace(0, 4, 300)
ax.loglog(xl, E + xl ** -al, color=A, lw=1.8)
ax.loglog(xl, xl ** -al, color=A, lw=1.2, ls=(0, (3, 2)))
ax.axhline(E, color=lm.GRAY, lw=0.8, ls=":")
ax.text(1e4, E * 0.85, "floor $E=0.2$", color=lm.GRAY, fontsize=7.5, va="top", ha="right")
ax.text(40, 0.5, "$E + x^{-1/2}$", color=A, fontsize=8)
ax.text(1.2, 0.0125, "$y - E$: straight again", color=A, fontsize=7.5)
ax.set_ylim(8e-3, 1.6)
ax.set_xlabel("$x$ (log scale)", labelpad=1)
ax.set_title("(c) with a floor", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch03_powerlaw")
