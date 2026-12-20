"""Ch 8: why repeated attacks keep working: heterogeneity gives a power law.

Each harmful prompt i has a per-attempt jailbreak success probability p_i.
After k independent attempts the prompt is still unbroken with probability
(1 - p_i)^k. Two populations with the same mean p = 0.1:
  * homogeneous: every p_i = 0.1, so unbroken fraction = 0.9^k;
  * heterogeneous: p_i ~ Beta(0.5, 4.5), so unbroken fraction
    = B(0.5, 4.5 + k) / B(0.5, 4.5) ~ [Gamma(5)/Gamma(4.5)] k^-0.5.
(a) Attack success rate (fraction of prompts broken at least once) vs k.
(b) Unbroken fraction on log-log axes, with the asymptote. Dots: seeded
simulation with 20,000 prompts (geometric first-success times).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import betaln, gammaln
import lmstyle as lm

lm.setup(accent="2E86C1")
a, b = 0.5, 4.5
k = np.unique(np.round(np.logspace(0, 4, 300)).astype(int))
U_het = np.exp(betaln(a, b + k) - betaln(a, b))
U_hom = 0.9 ** k
asym = np.exp(gammaln(a + b) - gammaln(b)) * k ** (-a)

rng = np.random.default_rng(4)
p = rng.beta(a, b, 20000)
first = rng.geometric(np.clip(p, 1e-12, 1))   # attempt at which it first breaks
ks = np.array([1, 3, 10, 30, 100, 300, 1000, 3000, 10000])
sim = np.array([(first > kk).mean() for kk in ks])
first_h = rng.geometric(0.1, 20000)
ksh = np.array([1, 3, 10, 30, 60])
simh = np.array([(first_h > kk).mean() for kk in ksh])

fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2, gridspec_kw=dict(wspace=0.32))
a1.plot(k, 1 - U_hom, color=lm.GRAY, lw=1.8)
a1.plot(k, 1 - U_het, color=lm.CORAL, lw=1.8)
a1.text(1.3, 0.93, "every prompt\nequally hard\n($p = 0.1$)", color=lm.GRAY, fontsize=7.5, va="top")
a1.text(150, 0.70, "hardness varies\n(same mean $p$)", color=lm.CORAL, fontsize=7.5, va="top")
a1.set_xscale("log"); a1.set_xlim(1, 1e4); a1.set_ylim(0, 1.08)
a1.set_xlabel("attempts per prompt $k$")
a1.set_ylabel("attack success rate")
a1.set_title("(a) more attempts, more prompts broken", loc="left", fontsize=8.5)

a2.loglog(k, U_hom, color=lm.GRAY, lw=1.8)
a2.loglog(k, U_het, color=lm.CORAL, lw=1.8)
a2.loglog(k, asym, color=lm.INK, lw=0.8, ls=(0, (3, 2)))
a2.loglog(ks, sim, "o", ms=4.2, color=lm.CORAL, mec="white", mew=0.7, zorder=4)
a2.loglog(ksh, simh, "o", ms=4.2, color=lm.GRAY, mec="white", mew=0.7, zorder=4)
a2.text(1.4, 2.2e-4, "equally hard:\n$0.9^k$ (exponential)", color=lm.GRAY, fontsize=7.5)
lm.annotate(a2, "power law $\\approx 2.06\\,k^{-1/2}$:\nquadruple $k$ to halve it", xy=(300, 2.06 * 300 ** -0.5),
            xytext=(30, 3e-3))
a2.set_xlim(1, 1e4); a2.set_ylim(1e-4, 1.5)
a2.set_xlabel("attempts per prompt $k$")
a2.set_ylabel("fraction of prompts still unbroken")
a2.set_title("(b) the same on log--log axes", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch08_attack")
