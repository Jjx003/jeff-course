"""Ch 6: why Constitutional AI samples a principle for every comparison.

Model: for a pair of responses the intended preference is Delta ~ N(0, 1)
(log-odds). Asking the judge under principle k gives Delta_k = Delta + e_k,
where the wording noise e_k has variance s^2 = 2.25 and correlation rho
between principles (rho = the part of the judge's error that every principle
shares). Averaging K principles leaves noise variance
    s^2 (rho + (1 - rho) / K),
and the averaged verdict agrees in sign with Delta with probability
    1 - arccos( 1 / sqrt(1 + s^2 (rho + (1 - rho)/K)) ) / pi.
Curves: that formula. Dots: Monte Carlo (100,000 seeded pairs, averaging the
judges' probabilities rather than their log-odds). Dashed: the K -> inf
limits.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import expit as sig
import lmstyle as lm

lm.setup(accent="2E86C1")
s2 = 2.25
acc = lambda K, rho: 1 - np.arccos(1 / np.sqrt(1 + s2 * (rho + (1 - rho) / K))) / np.pi
fig, ax = lm.figure("text", aspect=0.52)
K = np.arange(1, 33)
rng = np.random.default_rng(5)
cols = {0.0: lm.ACCENT, 0.3: lm.PURPLE, 0.7: lm.CORAL}
for rho, col in cols.items():
    ax.plot(K, acc(K, rho), color=col, lw=1.8)
    lim = acc(np.inf, rho)
    ax.axhline(lim, color=col, lw=0.7, ls=(0, (3, 2)), xmin=0.0, xmax=1)
    for k in (1, 2, 4, 8, 16, 32):
        n = 100000
        D = rng.standard_normal(n)
        e = (np.sqrt(rho * s2) * rng.standard_normal(n)[:, None]
             + np.sqrt((1 - rho) * s2) * rng.standard_normal((n, k)))
        m = ((sig(D[:, None] + e).mean(1) > 0.5) == (D > 0)).mean()
        ax.plot(k, m, "o", ms=4, color=col, mec="white", mew=0.6, zorder=4)
    print(f"rho={rho}: K=1 {acc(1, rho):.3f}, K=16 {acc(16, rho):.3f}, limit {lim:.3f}")
ax.text(33, acc(32, 0.0), "independent wording noise\n($\\rho=0$)", color=lm.ACCENT,
        fontsize=7.5, va="center")
ax.text(33, acc(32, 0.3) - 0.005, "$\\rho=0.3$", color=lm.PURPLE, fontsize=7.5, va="center")
ax.text(33, acc(32, 0.7) - 0.006, "mostly shared\nblind spots ($\\rho=0.7$)", color=lm.CORAL,
        fontsize=7.5, va="center")
lm.annotate(ax, "the floor that no amount\nof averaging removes", xy=(20, acc(np.inf, 0.3)),
            xytext=(13, 0.62), color=lm.PURPLE)
ax.set_xlim(0, 32.5)
ax.set_ylim(0.6, 1.0)
ax.set_xticks([1, 4, 8, 16, 24, 32])
ax.set_xlabel("principles averaged per comparison, $K$")
ax.set_ylabel("agreement with the\nintended preference")
lm.save(fig, __file__, "ch06_ensemble")
