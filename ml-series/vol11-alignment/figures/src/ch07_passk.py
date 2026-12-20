"""Ch 7: sharpening raises pass@1 but cannot raise coverage.

A synthetic population of 20,000 prompts: 15% that the base model never
solves (p = 0) and the rest with p ~ Beta(0.5, 1.5). The RL-trained model is
taken to be the exact KL-regularised optimum for a 0/1 verifier, which turns
each prompt's p into p e^{1/beta} / (p e^{1/beta} + 1 - p).
(a) Histogram of per-prompt solve rates, base vs. beta = 0.5.
(b) pass@k = E[1 - (1 - p)^k] for the base and two betas. Dots: the unbiased
estimator 1 - C(n - c, k) / C(n, k) of Chen et al. (2021), computed from
n = 100 seeded samples per prompt for 2,000 prompts of the base model.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.special import gammaln
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(7)
N = 20000
p = rng.beta(0.5, 1.5, N)
p[rng.random(N) < 0.15] = 0.0


def tilt(p, b):
    e = np.exp(1 / b)
    return p * e / (p * e + 1 - p)


def passk(p, k):
    return (1 - (1 - p) ** k).mean()


def log_comb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def est(c, n, k):  # unbiased pass@k estimate per prompt
    out = np.ones_like(c, dtype=float)
    m = n - c >= k
    out[m] = 1 - np.exp(log_comb(n - c[m], k) - log_comb(n, k))
    return out


cov = (p > 0).mean()
print("coverage", cov, "pass@1 base", p.mean(), "b=1", tilt(p, 1).mean(), "b=.5", tilt(p, .5).mean())

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.3))
bins = np.linspace(0, 1, 21)
pos = p[p > 0]
a1.hist(pos, bins=bins, color=lm.GRAY, alpha=0.45)
a1.hist(tilt(pos, 0.5), bins=bins, histtype="step", color=lm.ACCENT, lw=1.6)
nz = (p == 0).sum()
a1.bar(-0.05, nz, width=0.04, color=lm.CORAL, alpha=0.8)
lm.annotate(a1, "never solved (15%):\nstays at $p = 0$ after RL", xy=(-0.05, nz),
            xytext=(0.16, 5500), color=lm.CORAL)
a1.text(0.3, 1350, "base model", fontsize=7.5, color="#666666")
a1.text(0.6, 2000, "after RL\n($\\beta = 0.5$)", fontsize=7.5, color=lm.ACCENT)
a1.set_xlabel("per-prompt solve rate $p$")
a1.set_ylabel("number of prompts")
a1.set_xlim(-0.09, 1)
a1.set_ylim(0, 6900)
a1.set_title("(a) mass moves right, except at zero", loc="left", fontsize=8.5)

ks = np.unique(np.round(np.logspace(0, 3, 40)).astype(int))
a2.axhline(cov, color=lm.CORAL, lw=0.9, ls=(0, (3, 2)))
a2.text(1.05, cov + 0.02, f"coverage ceiling: {cov:.0%} of prompts have $p>0$",
        fontsize=7.3, color=lm.CORAL)
for b, col, lab in [(None, lm.GRAY, "base"), (1.0, lm.GOLD, "RL, $\\beta=1$"),
                    (0.5, lm.ACCENT, "RL, $\\beta=0.5$")]:
    pp = p if b is None else tilt(p, b)
    y = np.array([passk(pp, k) for k in ks])
    a2.plot(ks, y, color=col, lw=1.8)
    yl = {None: 0.16, 1.0: 0.24, 0.5: 0.32}[b]
    a2.plot([60, 110], [yl, yl], color=col, lw=1.8)
    a2.text(130, yl, lab, color=col, fontsize=7.5, va="center")
# estimator check on a subsample
sub = p[:2000]
n = 100
c = rng.binomial(n, sub)
for k in (1, 4, 16, 64):
    a2.plot(k, est(c, n, k).mean(), "o", ms=4, color=lm.GRAY, mec="white", mew=0.7, zorder=4)
a2.text(70, 0.6, "dots: estimated from\n100 samples per prompt", fontsize=7, color="#666666")
a2.set_xscale("log")
a2.set_xlim(1, 1000)
a2.set_ylim(0, 1)
a2.set_xlabel("$k$, attempts per prompt")
a2.set_ylabel("pass@$k$")
a2.set_title("(b) the gap closes as $k$ grows", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_passk")
