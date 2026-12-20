"""Ch 1: the capability is latent -- best-of-n sampling.

If one sample is good with probability p, the chance that at least one of n
independent samples is good is 1-(1-p)^n. Dots: a Monte Carlo check (20,000
trials per point, seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(1)
n = np.arange(1, 65)
ns = np.array([1, 2, 4, 8, 16, 32, 64])
fig, ax = lm.figure("text", aspect=0.5)
cols = [lm.GRAY, lm.PURPLE, lm.ACCENT]
for p, c, lab in zip([0.02, 0.1, 0.35], cols, ["p = 0.02", "p = 0.10", "p = 0.35"]):
    ax.plot(n, 1 - (1 - p) ** n, color=c, lw=2)
    sim = [(rng.random((20000, k)) < p).any(axis=1).mean() for k in ns]
    ax.scatter(ns, sim, s=14, color=c, edgecolor="white", linewidth=0.6, zorder=3)
ax.set_xscale("log", base=2)
ax.set_xticks(ns)
ax.set_xticklabels([str(k) for k in ns])
ax.set_xlim(0.9, 64)
ax.set_ylim(0, 1.04)
ax.set_xlabel("number of samples $n$ drawn from the base model")
ax.set_ylabel("P(at least one good answer)")
ax.axhline(1, color="#DDDDDD", lw=0.6, zorder=0)
ax.text(1.06, 0.63, "$p = 0.35$", color=cols[2], fontsize=8, ha="left")
ax.text(5.6, 0.52, "$p = 0.10$", color=cols[1], fontsize=8, ha="right")
ax.text(60, 0.80, "$p = 0.02$", color=cols[0], fontsize=8, ha="right")
lm.annotate(ax, "rare by default, findable by sampling", xy=(32, 1 - 0.98 ** 32),
            xytext=(6.5, 0.035), color=lm.GRAY)
lm.save(fig, __file__, "ch01_bestofn")
