"""Chapter 5: depth is multiplication.
The norm of a signal pushed through L random linear layers W ~ N(0, c^2/n),
for several gains c. Lines: median over 40 random networks; bands: 10-90%.
Dashed: the prediction c^ell."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(5)
n, L, trials = 100, 60, 40
gains = [0.8, 0.9, 1.0, 1.1, 1.25]
cols = [lm.BLUE, lm.TEAL, lm.ACCENT, lm.GOLD, lm.CORAL]

fig, ax = lm.figure("text", aspect=0.66)
ells = np.arange(L + 1)
for c, col in zip(gains, cols):
    norms = np.empty((trials, L + 1))
    for t in range(trials):
        h = rng.standard_normal(n); h /= np.linalg.norm(h)
        norms[t, 0] = 1.0
        for l in range(1, L + 1):
            W = rng.standard_normal((n, n)) * c / np.sqrt(n)
            h = W @ h
            norms[t, l] = np.linalg.norm(h)
    lo, med, hi = np.percentile(norms, [10, 50, 90], axis=0)
    ax.fill_between(ells, lo, hi, color=col, alpha=0.16, lw=0)
    ax.plot(ells, med, color=col, lw=1.8)
    ax.plot(ells, c ** ells, color=col, lw=0.8, ls=(0, (3, 2)), alpha=0.9)
    ax.text(L + 1.2, med[-1], rf"$c={c:g}$", color=col, fontsize=8.5, va="center")
ax.set_yscale("log")
ax.set_xlim(0, L); ax.set_ylim(1e-6, 1e6)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6])
ax.set_xlabel(r"layer $\ell$")
ax.set_ylabel(r"signal size $\|\mathbf{h}^{(\ell)}\|$")
ax.axhline(1, color="#DDDDDD", lw=0.6, zorder=0)
lm.annotate(ax, r"$1.25^{60}\approx 6.5\times10^{5}$", xy=(55, 2.6e5), xytext=(22, 1.5e5), color=lm.CORAL)
lm.annotate(ax, r"$0.8^{60}\approx 1.5\times10^{-6}$", xy=(57, 3e-6), xytext=(24, 2.5e-6), color=lm.BLUE)
lm.annotate(ax, "dashed: $c^{\\ell}$\nsolid: median of 40 nets", xy=(12, 1.1**12), xytext=(2, 2e3), color=lm.GRAY)
lm.save(fig, __file__, "ch05_products")
