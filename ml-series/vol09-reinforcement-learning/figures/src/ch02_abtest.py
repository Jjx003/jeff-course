"""Ch02: a classical A/B test vs Thompson sampling on two page designs.

Simulated: conversion rates 0.10 (A, current page) and 0.12 (B, new page), 20,000
visitors. The A/B test splits the first 2n visitors evenly, n = 3,839 per arm (the
textbook sample size for a two-sided 5% test with 80% power), then sends everyone
to whichever arm converted better in the test. Thompson sampling uses Beta(1,1)
priors. 2,000 seeded runs each.

ch02_abtest.pdf -- (a) share of visitors shown B; (b) expected conversions lost.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy import stats
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT
MU = np.array([0.10, 0.12])
T, R = 20000, 2000
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
n = int(np.ceil((za + zb) ** 2 * (MU[0] * (1 - MU[0]) + MU[1] * (1 - MU[1])) / (MU[1] - MU[0]) ** 2))
print("A/B sample size per arm:", n)

rng = np.random.default_rng(99)
# --- A/B test: during the test exactly half the visitors (alternating) see each arm
conv = rng.binomial(n, MU[:, None], size=(2, R))          # conversions in the test
pick_B = conv[1] > conv[0]
ties = conv[1] == conv[0]
pick_B = np.where(ties, rng.random(R) < 0.5, pick_B)
print("A/B picks B in fraction:", pick_B.mean())
shareB_ab = np.empty(T)
shareB_ab[:2 * n] = 0.5
shareB_ab[2 * n:] = pick_B.mean()
gap = MU[1] - MU[0]
reg_ab = np.cumsum(gap * (1 - shareB_ab))

# --- Thompson sampling
S = np.zeros((R, 2)); F = np.zeros((R, 2)); rows = np.arange(R)
shareB_ts = np.empty(T)
for t in range(T):
    a = rng.beta(S + 1, F + 1).argmax(1)
    r = rng.random(R) < MU[a]
    S[rows, a] += r; F[rows, a] += ~r
    shareB_ts[t] = a.mean()
reg_ts = np.cumsum(gap * (1 - shareB_ts))
print("regret at T: A/B", reg_ab[-1], "TS", reg_ts[-1])
print("regret at 2n: A/B", reg_ab[2 * n - 1], "TS", reg_ts[2 * n - 1])
print("TS share of B at 2n, T:", shareB_ts[2 * n - 1], shareB_ts[-1])

fig, (ax1, ax2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.3))
ts = np.arange(1, T + 1)
ax1.axvspan(0, 2 * n, color=lm.GRAY, alpha=0.10, lw=0)
ax1.text(n, 4, "A/B test running\n(50/50 split)", ha="center", fontsize=8, color=lm.GRAY)
ax1.plot(ts, 100 * shareB_ab, color=lm.CORAL, lw=1.6)
ax1.plot(ts, 100 * shareB_ts, color=A, lw=1.6)
ax1.set_xlim(0, T); ax1.set_ylim(0, 105)
ax1.set_xlabel("visitor number")
ax1.set_ylabel("% of visitors shown B")
ax1.text(T * 0.98, 86, "A/B test, then\ndeploy the winner", color=lm.CORAL,
         ha="right", va="top", fontsize=8)
lm.annotate(ax1, "Thompson\nsampling", xy=(2500, 100 * shareB_ts[2499]), xytext=(9500, 58), color=A)
ax1.set_xticks([0, 5000, 10000, 15000, 20000])
ax1.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
ax1.text(-0.14, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")

ax2.axvspan(0, 2 * n, color=lm.GRAY, alpha=0.10, lw=0)
ax2.plot(ts, reg_ab, color=lm.CORAL, lw=1.6)
ax2.plot(ts, reg_ts, color=A, lw=1.6)
ax2.set_xlim(0, T); ax2.set_ylim(0, 1.18 * reg_ab[-1])
ax2.set_xlabel("visitor number")
ax2.set_ylabel("conversions lost (regret)")
ax2.text(T * 0.98, reg_ab[-1] + 3, f"A/B: {reg_ab[-1]:.0f}", color=lm.CORAL, ha="right",
         va="bottom", fontsize=8)
ax2.text(T * 0.98, reg_ts[-1] + 3, f"Thompson: {reg_ts[-1]:.0f}", color=A, ha="right",
         va="bottom", fontsize=8)
ax2.set_xticks([0, 5000, 10000, 15000, 20000])
ax2.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
ax2.text(-0.14, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_abtest")
