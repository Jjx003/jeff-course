"""Chapter 5: saturation of sigmoid and tanh.
(a) sigmoid and its derivative (max 1/4); (b) tanh and its derivative (max 1);
(c) the average slope E[phi'(a)] when the pre-activation a ~ N(0, s^2),
computed by numerical integration, as the spread s grows."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
sig = lambda z: 1 / (1 + np.exp(-z))
dsig = lambda z: sig(z) * (1 - sig(z))
dtanh = lambda z: 1 - np.tanh(z) ** 2

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
z = np.linspace(-6, 6, 600)

def panel(rect, f, df, ylim, fname, dfname, peak, label, sat):
    ax = fig.add_axes(rect)
    for side in (-1, 1):
        ax.axvspan(sat * side, 6 * side, color=lm.GRAY, alpha=0.10, lw=0)
    ax.plot(z, f(z), color=lm.ACCENT)
    ax.plot(z, df(z), color=lm.CORAL, lw=1.6)
    ax.axhline(peak, color=lm.CORAL, lw=0.6, ls=(0, (2, 2)))
    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_xlim(-6, 6); ax.set_ylim(*ylim)
    ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xlabel(r"$a$", labelpad=1)
    fig.text(rect[0], 0.98, label, fontsize=8.5, va="top")
    return ax

ax = panel([0.05, 0.17, 0.27, 0.68], sig, dsig, (-0.05, 1.1), "", "", 0.25,
           "(a) sigmoid", 3)
ax.text(-0.4, 0.8, r"$\sigma(a)$", color=lm.ACCENT, fontsize=8.5, ha="right")
ax.text(1.6, 0.3, r"$\sigma'(a)$", color=lm.CORAL, fontsize=8.5)
ax.text(-5.8, 0.28, r"max $\frac{1}{4}$", color=lm.CORAL, fontsize=7.5)
ax.text(-4.5, 0.62, "saturated", color=lm.GRAY, fontsize=7.5, ha="center", rotation=90)
ax.text(4.5, 0.42, "saturated", color=lm.GRAY, fontsize=7.5, ha="center", rotation=90)
ax.set_yticks([0, 0.25, 0.5, 1]); ax.set_yticklabels(["0", ".25", ".5", "1"])

ax = panel([0.385, 0.17, 0.27, 0.68], np.tanh, dtanh, (-1.1, 1.15), "", "", 1.0,
           "(b) tanh", 2)
ax.text(3.1, 0.72, r"$\tanh a$", color=lm.ACCENT, fontsize=8.5)
ax.text(-1.15, 0.6, r"$\tanh'(a)$", color=lm.CORAL, fontsize=8.5, ha="right")
ax.text(-5.8, 1.03, "max 1", color=lm.CORAL, fontsize=7.5, va="bottom")
ax.set_yticks([-1, 0, 1])

# (c) average slope as the pre-activations spread out
ax = fig.add_axes([0.725, 0.17, 0.27, 0.68])
s = np.linspace(0.05, 8, 200)
u = np.linspace(-12, 12, 4001); w = np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi); du = u[1] - u[0]
Es = np.array([np.sum(dsig(si * u) * w) * du for si in s])
Et = np.array([np.sum(dtanh(si * u) * w) * du for si in s])
ax.plot(s, Et, color=lm.PURPLE)
ax.plot(s, Es, color=lm.GOLD)
ax.text(1.6, 0.66, "tanh", color=lm.PURPLE, fontsize=8.5)
ax.text(3.0, 0.25, "sigmoid", color=lm.GOLD, fontsize=8.5)
ax.set_xlim(0, 8); ax.set_ylim(0, 1.05)
ax.set_xlabel(r"spread $\tau$ of $a\sim\mathcal{N}(0,\tau^2)$", labelpad=1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
lm.annotate(ax, "most units\nsaturated", xy=(6.5, Et[np.searchsorted(s, 6.5)]), xytext=(4.6, 0.55), color=lm.GRAY)
fig.text(0.725, 0.98, r"(c) average slope $\mathbb{E}[\phi'(a)]$", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch05_saturation")
