"""Ch 6: debate as binary search, versus spot-checking.

A dishonest argument of n steps contains exactly one false step. A judge
who can afford to check k = 10 steps, chosen at random, catches it with
probability min(1, k / n). In a debate, the honest debater narrows the
dispute by half each round, so after ceil(log2 n) rounds the judge checks a
single step; if the honest debater picks the wrong half with probability eps
in each round, the lie is caught with probability (1 - eps)^ceil(log2 n).
(a) Catch probability vs n. (b) The judge's work: steps checked by the
spot-checker needed for a 95% catch rate (0.95 n) vs rounds of debate
(ceil(log2 n)) plus one check. Exact formulas; dots in (a) are simulations
(20,000 seeded trials).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.32))
n = 2 ** np.arange(1, 21)
k = 10
R = np.ceil(np.log2(n))
nd = 2 ** np.linspace(1, 20, 300)
a1.plot(nd, np.minimum(1, k / nd), color=lm.CORAL, lw=1.8)
for eps, col, ls in ((0.0, lm.ACCENT, "-"), (0.02, lm.ACCENT, (0, (4, 2))),
                     (0.05, lm.ACCENT, (0, (1.5, 1.5)))):
    a1.plot(n, (1 - eps) ** R, color=col, lw=1.8, ls=ls)
rng = np.random.default_rng(2)
for nn in (16, 256, 4096):
    bad = rng.integers(0, nn, 20000)
    checks = np.array([rng.choice(nn, min(k, nn), replace=False) for _ in range(2000)])
    sp = (checks == bad[:2000, None]).any(1).mean()
    a1.plot(nn, sp, "o", ms=4, color=lm.CORAL, mec="white", mew=0.6, zorder=4)
    r = int(np.ceil(np.log2(nn)))
    ok = (rng.random((20000, r)) >= 0.05).all(1).mean()
    a1.plot(nn, ok, "o", ms=4, color=lm.ACCENT, mec="white", mew=0.6, zorder=4)
a1.set_xscale("log", base=2)
a1.set_xticks([2, 2 ** 5, 2 ** 10, 2 ** 15, 2 ** 20])
a1.set_xticklabels(["2", "32", "1,024", "32,768", "$2^{20}$"])
a1.set_ylim(0, 1.16)
a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a1.spines["left"].set_bounds(0, 1)
a1.text(2 ** 7, 1.025, "debate, perfect honest debater", color=lm.ACCENT, fontsize=7.5,
        va="bottom")
a1.text(2 ** 13.6, 0.56, "slips 2% of rounds", color=lm.ACCENT, fontsize=7.5)
a1.text(2 ** 14.3, 0.30, "slips 5%", color=lm.ACCENT, fontsize=7.5)
a1.text(2 ** 8.6, 0.13, "spot-check\n10 random steps", color=lm.CORAL, fontsize=7.5)
a1.set_xlabel("length of the argument, $n$ steps")
a1.set_ylabel("P(the false step is exposed)")
a1.set_title("(a) catching one false step", loc="left", fontsize=8.5)

a2.loglog(n, 0.95 * n, color=lm.CORAL, lw=1.8)
a2.loglog(n, R + 1, color=lm.ACCENT, lw=1.8)
a2.text(2 ** 9, 0.95 * 2 ** 9 * 2.2, "spot-checker,\n95% catch rate", color=lm.CORAL,
        fontsize=7.5, ha="right")
a2.text(2 ** 10, 30, "debate: $\\lceil\\log_2 n\\rceil$ rounds,\nthen one check", color=lm.ACCENT,
        fontsize=7.5)
a2.set_xticks([2, 2 ** 5, 2 ** 10, 2 ** 15, 2 ** 20])
a2.set_xticklabels(["2", "32", "1,024", "32,768", "$2^{20}$"])
a2.set_xlabel("length of the argument, $n$ steps")
a2.set_ylabel("judge's work")
a2.set_title("(b) the judge's workload", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_debate")
