"""Ch 7: why outcome rewards can mislead, and how rollouts locate a bad step.

(a) A solution has n steps; each step is wrong independently with
    probability eps = 0.05. If every step is right the final answer is right;
    if any step is wrong the final answer is still right with probability
    lam (luck, compensating errors, a multiple-choice guess). By Bayes,
      P(flawed | right answer) = (1 - (1-eps)^n) lam / [(1-eps)^n + (1 - (1-eps)^n) lam].
(b) Monte Carlo step labels for the five-step solution of Example 7.x
    (error at step 4). Toy model of completions: each remaining step is
    wrong with probability eps = 0.06; once an error is on the page a
    completion still reaches the right answer with probability 0.15 (it may
    notice and fix it). After the final step the answer is fixed. Dots: 16
    seeded rollouts per prefix (+/- one standard error); diamonds: exact.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
fig, (a1, a2) = lm.figure("wide", aspect=0.37, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.28))
n = np.arange(1, 31)
eps = 0.05
for lam, col in [(0.05, lm.GOLD), (0.25, lm.ACCENT), (0.5, lm.PURPLE)]:
    a = (1 - eps) ** n
    y = (1 - a) * lam / (a + (1 - a) * lam)
    a1.plot(n, y, color=col, lw=1.7)
    a1.text(29.5, y[-1] + 0.025, f"luck $\\lambda = {lam}$", color=col, fontsize=7.3,
            ha="right", va="bottom")
a10 = (1 - eps) ** 10
y10 = (1 - a10) * 0.25 / (a10 + (1 - a10) * 0.25)
a1.plot([10], [y10], "o", ms=4.5, color=lm.ACCENT, mec="white", mew=0.7, zorder=4)
lm.annotate(a1, f"{y10:.0%} at $n = 10$", xy=(10, y10), xytext=(3, 0.38))
a1.set_xlim(0, 30); a1.set_ylim(0, 0.72)
a1.set_xlabel("steps in the solution, $n$")
a1.set_ylabel("P(a step is wrong $\\mid$ answer right)")
a1.set_title("(a) right for the wrong reasons", loc="left", fontsize=8.5)

EPS2, REC, K = 0.06, 0.15, 16
steps = ["question\nonly", "1: time\n= dist\n/ speed", "2: 150/60\n= 2.5 h", "3: 2.5 h\n= 2 h\n30 min",
         "4: 9:40\n+ 2:30\n= 11:10", "5: answer\n11:10"]
T = len(steps) - 1   # 5 steps
true = []
for t in range(T + 1):
    if t <= 3:      # prefix still correct, 5 - t steps to go
        a = (1 - EPS2) ** (T - t)
        true.append(a + (1 - a) * REC if T - t > 0 else 1.0)
    elif t < T:     # error on the page, completion may still recover
        true.append(REC)
    else:           # final answer written, and it is wrong
        true.append(0.0)
true = np.array(true)
rng = np.random.default_rng(4)
est = rng.binomial(K, true) / K
se = np.sqrt(np.maximum(est * (1 - est), 1e-9) / K)
x = np.arange(T + 1)
a2.plot(x, true, color="#999999", lw=0.9, ls=(0, (3, 2)), zorder=1)
a2.plot(x, true, "D", ms=4.5, mfc="white", mec="#777777", mew=0.9, zorder=2)
cols = [lm.GREEN] * 4 + [lm.CORAL] * 2
for xi, e, s_, c in zip(x, est, se, cols):
    a2.errorbar(xi, e, yerr=s_, fmt="o", ms=5, color=c, mec="white", mew=0.7,
                elinewidth=1.1, capsize=2, zorder=3)
    a2.text(xi + 0.13, e + 0.03, f"{int(round(e * K))}/{K}", fontsize=6.8, color=c)
lm.annotate(a2, "value collapses:\nthe error is in step 4", xy=(4, est[4] + 0.04),
            xytext=(1.6, 0.36), color=lm.CORAL)
a2.set_xticks(x)
a2.set_xticklabels(steps, fontsize=6.6)
a2.set_xlim(-0.4, T + 0.5); a2.set_ylim(-0.05, 1.08)
a2.set_ylabel("P(rollouts reach 12:10)")
a2.set_title("(b) Monte Carlo labels for each prefix", loc="left", fontsize=8.5)
print("true", true.round(3), "est", est)
lm.save(fig, __file__, "ch07_process")
