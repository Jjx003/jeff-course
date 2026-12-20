"""Chapter 5: ReLU and friends. Top row: the functions; bottom row: their
derivatives. Leaky ReLU drawn with slope 0.1 so the leak is visible
(0.01 is the common default)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="283593")
x = np.linspace(-4, 3, 800)
sig = lambda z: 1 / (1 + np.exp(-z))
alpha = 0.1
fams = [
    ("ReLU", np.maximum(0, x), np.where(x > 0, 1.0, 0.0), r"$\max(0,a)$"),
    ("leaky ReLU", np.where(x > 0, x, alpha * x), np.where(x > 0, 1.0, alpha), r"$\max(\alpha a,a)$"),
    ("GELU", x * norm.cdf(x), norm.cdf(x) + x * norm.pdf(x), r"$a\,\Phi(a)$"),
    ("SiLU / swish", x * sig(x), sig(x) * (1 + x * (1 - sig(x))), r"$a\,\sigma(a)$"),
]
fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 2.9), sharex=True,
                         gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.18, wspace=0.28))
for j, (name, f, df, formula) in enumerate(fams):
    ax = axes[0, j]
    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.plot(x, x, color="#E3E3E3", lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.plot(x, f, color=lm.ACCENT)
    ax.set_ylim(-1, 3); ax.set_yticks([0, 1, 2, 3])
    ax.set_title(name, fontsize=9, loc="left")
    ax.text(-3.8, 2.45, formula, fontsize=8.5, color=lm.ACCENT)
    ax = axes[1, j]
    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
    ax.axhline(1, color="#EEEEEE", lw=0.6, zorder=0)
    if j < 2:   # draw the jump of the piecewise derivatives cleanly
        ax.plot(x[x < 0], df[x < 0], color=lm.CORAL, lw=1.6)
        ax.plot(x[x > 0], df[x > 0], color=lm.CORAL, lw=1.6)
    else:
        ax.plot(x, df, color=lm.CORAL, lw=1.6)
    ax.set_ylim(-0.2, 1.25); ax.set_yticks([0, 1])
    ax.set_xticks([-4, -2, 0, 2]); ax.set_xlabel(r"$a$", labelpad=0)
axes[1, 0].set_ylabel("slope", fontsize=8.5, labelpad=2)
axes[0, 0].set_ylabel("value", fontsize=8.5, labelpad=2)
# annotations on the interesting features
lm.annotate(axes[1, 0], "slope 0:\nno signal", xy=(-2, 0.0), xytext=(-3.9, 0.45), color=lm.GRAY)
lm.annotate(axes[1, 1], r"slope $\alpha$", xy=(-2.2, alpha), xytext=(-3.9, 0.55), color=lm.GRAY)
m = np.argmin(fams[2][1])
lm.annotate(axes[0, 2], "dips to\n$-0.17$", xy=(x[m], fams[2][1][m]), xytext=(-3.9, 0.9), color=lm.GRAY)
m = np.argmin(fams[3][1])
lm.annotate(axes[0, 3], "dips to\n$-0.28$", xy=(x[m], fams[3][1][m]), xytext=(-3.9, 0.9), color=lm.GRAY)
lm.annotate(axes[1, 2], "overshoots\n1 a little", xy=(1.3, 1.13), xytext=(-3.95, 0.5), color=lm.GRAY)
lm.save(fig, __file__, "ch05_relufamily")
