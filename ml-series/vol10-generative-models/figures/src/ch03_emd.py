"""Chapter 3: the earth mover's (Wasserstein-1) distance in one dimension
(Figure ch03_emd).

p (green) = 0.5 N(-1.6, 0.4^2) + 0.5 N(0.2, 0.4^2);  q (accent) = N(1.4, 0.6^2).
(a) The optimal way to move p's sand onto q's in 1D is to keep the order:
    the sand at p's u-quantile goes to q's u-quantile.  Arrows show this
    for u = 0.05, 0.15, ..., 0.95.
(b) The CDFs; the shaded area between them is W1 = int |F_p - F_q| dx,
    checked against the quantile formula W1 = int_0^1 |F_p^-1(u) - F_q^-1(u)| du.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="C2185B")
x = np.linspace(-4, 5, 9001); dx = x[1] - x[0]
p = 0.5 * norm.pdf(x, -1.6, 0.4) + 0.5 * norm.pdf(x, 0.2, 0.4)
q = norm.pdf(x, 1.4, 0.6)
Fp = 0.5 * norm.cdf(x, -1.6, 0.4) + 0.5 * norm.cdf(x, 0.2, 0.4)
Fq = norm.cdf(x, 1.4, 0.6)
W_cdf = np.sum(np.abs(Fp - Fq)) * dx
u = (np.arange(200000) + 0.5) / 200000
W_q = np.mean(np.abs(np.interp(u, Fp, x) - np.interp(u, Fq, x)))
print(f"W1 via CDFs = {W_cdf:.4f}, via quantiles = {W_q:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25),
                        gridspec_kw=dict(wspace=0.25))
ax = axs[0]
ax.fill_between(x, p, color=lm.GREEN, alpha=0.2, lw=0); ax.plot(x, p, color=lm.GREEN, lw=1.2)
ax.fill_between(x, q, color=lm.ACCENT, alpha=0.15, lw=0); ax.plot(x, q, color=lm.ACCENT, lw=1.2)
for k, uu in enumerate(np.arange(0.05, 1.0, 0.1)):
    a = np.interp(uu, Fp, x); b = np.interp(uu, Fq, x)
    y = 1.62 - 0.072 * k
    ax.annotate("", xy=(b, y), xytext=(a, y),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.plot([a], [y], "o", ms=2, color=lm.GREEN); ax.plot([b], [y], "o", ms=2, color=lm.ACCENT)
ax.set_xlim(-3, 3.5); ax.set_ylim(0, 1.7); ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("$x$", labelpad=1)
ax.text(-2.9, 0.42, "$p$", color=lm.GREEN, fontsize=9)
ax.text(2.4, 0.42, "$q$", color=lm.ACCENT, fontsize=9)
ax.set_title("(a) move each grain, keeping order", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
ax.fill_between(x, Fp, Fq, color=lm.BLUE, alpha=0.22, lw=0)
ax.plot(x, Fp, color=lm.GREEN, lw=1.3); ax.plot(x, Fq, color=lm.ACCENT, lw=1.3)
ax.set_xlim(-3, 3.5); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("$x$", labelpad=1)
ax.text(-2.85, 0.62, "$F_p$", color=lm.GREEN, fontsize=8.5)
ax.text(2.0, 0.55, "$F_q$", color=lm.ACCENT, fontsize=8.5)
ax.text(0.25, 0.39, f"area\n$= W_1$\n$\\approx {W_cdf:.2f}$", color=lm.BLUE, fontsize=7.5,
        ha="center", va="center", linespacing=1.0)
ax.set_title("(b) area between the CDFs", fontsize=8.5, loc="left", pad=3)
lm.save(fig, __file__, "ch03_emd")
