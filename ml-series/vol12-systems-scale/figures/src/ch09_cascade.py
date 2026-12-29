"""Chapter 9: a two-model cascade (synthetic).

60% of queries are easy: the small model is right with probability
U(0.93, 0.99) and the large one 0.01 more often. 40% are hard: small
U(0.20, 0.60), large U(0.70, 0.90). The small model's confidence is its
true probability of being right, blurred by Gaussian noise (sd 0.8) on the
logit scale. Cascade: run the small model;
if its confidence < tau, also run the large model and use its answer.
Costs per query: small 1, large 10 (relative units).
(a) Accuracy against expected cost as tau sweeps, with an oracle router.
(b) Expected cost relative to always using the large model, against the
deferral rate, for three cost ratios c_s/c_l (equation in the text).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(5)
n = 200_000
easy = rng.random(n) < 0.6
ps = np.where(easy, rng.uniform(0.93, 0.99, n), rng.uniform(0.20, 0.60, n))
pl = np.where(easy, np.minimum(ps + 0.01, 0.995), rng.uniform(0.70, 0.90, n))
cs_ok = rng.random(n) < ps
cl_ok = rng.random(n) < pl
logit = np.log(ps / (1 - ps)) + rng.normal(0, 0.8, n)
conf = 1 / (1 + np.exp(-logit))
CS, CL = 1.0, 10.0

taus = np.linspace(0.0, 1.0, 201)
acc, cost, dfr = [], [], []
for t in taus:
    defer = conf < t
    acc.append(np.where(defer, cl_ok, cs_ok).mean())
    cost.append(CS + CL * defer.mean())
    dfr.append(defer.mean())
acc, cost, dfr = map(np.array, (acc, cost, dfr))
# oracle: small if small right, else large
orc_acc = np.where(cs_ok, True, cl_ok).mean()
orc_cost = CS + CL * (~cs_ok).mean()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6), gridspec_kw=dict(wspace=0.32))
ax1.plot(cost, acc * 100, color=lm.ACCENT)
ax1.plot([CS], [cs_ok.mean() * 100], "o", color=lm.CORAL, ms=4)
ax1.text(CS + 0.3, cs_ok.mean() * 100 - 0.9, "small model only", color=lm.CORAL, fontsize=7.5, va="top")
ax1.plot([CL], [cl_ok.mean() * 100], "s", color=lm.PURPLE, ms=4)
ax1.text(CL - 0.2, cl_ok.mean() * 100 - 1.2, "large\nonly", color=lm.PURPLE, fontsize=7.5, ha="right",
         va="top")
ax1.plot([orc_cost], [orc_acc * 100], "*", color=lm.GOLD, ms=8)
ax1.text(orc_cost + 0.3, orc_acc * 100 + 0.4, "oracle router", color="#9A6B12", fontsize=7.5)
# operating point: tau with accuracy within 1 pt of large-only at least cost
target = cl_ok.mean() - 0.01
ok = np.flatnonzero(acc >= target)
i = ok[np.argmin(cost[ok])]
ax1.plot([cost[i]], [acc[i] * 100], "o", color=lm.ACCENT, ms=4)
lm.annotate(ax1, f"$\\tau={taus[i]:.2f}$: defers {dfr[i]:.0%},\ncost {cost[i]:.1f}, "
            f"accuracy {acc[i]:.1%}", xy=(cost[i], acc[i] * 100), xytext=(4.6, 77), color=lm.ACCENT)
ax1.set_xlabel("expected cost per query (small model = 1)")
ax1.set_ylabel("accuracy (%)")
ax1.set_xlim(0, 11.5)
ax1.set_ylim(65, 99)
ax1.set_title("(a) the cascade's trade-off curve", loc="left", fontsize=8.5)

f = np.linspace(0, 1, 100)
for r, col, yl in [(0.05, lm.GREEN, 0.97), (0.1, lm.ACCENT, 1.13), (0.3, lm.CORAL, 1.3)]:
    ax2.plot(f * 100, (r + f), color=col, lw=1.4)
    ax2.text(101, yl, f"$c_s/c_\\ell={r}$", color=col, fontsize=7.5, va="center")
ax2.axhline(1, color=lm.INK, lw=0.7, ls=(0, (2, 2)))
ax2.text(2, 1.03, "always large", fontsize=7.5)
ax2.set_xlabel("deferral rate (%)")
ax2.set_ylabel("cost / cost of always-large")
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 1.35)
ax2.set_title("(b) the break-even deferral rate", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_cascade")
print("small acc", cs_ok.mean(), "large acc", cl_ok.mean(), "oracle", orc_acc, orc_cost)
print("op tau", taus[i], "defer", dfr[i], "cost", cost[i], "acc", acc[i])
for t in [0.5, 0.7, 0.8, 0.9]:
    j = np.argmin(abs(taus - t)); print(t, dfr[j], cost[j], acc[j])
