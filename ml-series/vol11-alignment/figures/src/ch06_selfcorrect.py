"""Ch 6: self-correction as a two-state Markov chain.

Each round of "critique your answer, then revise it" turns a wrong answer
into a right one with probability a = p_fix and a right answer into a wrong one with
probability b = p_break. Accuracy evolves as p_{t+1} = a + (1 - a - b) p_t,
with fixed point p* = a / (a + b). Three scenarios:
  coral : p0 = 0.75, a = 0.10, b = 0.05   (critic with no outside information)
  accent: p0 = 0.40, a = 0.30, b = 0.05   (weak first draft, useful critic)
  green : p0 = 0.75, a = 0.30, b = 0.00   (an external check, e.g. unit tests)
(a) The change per round, a(1 - p) - b p, as a function of current accuracy
p; arrows show which way accuracy flows. (b) Accuracy over rounds; dots are a
simulation of 2,000 questions per scenario (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
sc = [(0.75, 0.10, 0.05, lm.CORAL, "no outside\ninformation"),
      (0.40, 0.30, 0.05, lm.ACCENT, "weak draft,\nuseful critic"),
      (0.75, 0.30, 0.00, lm.GREEN, "external check (tests)")]
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.3))
p = np.linspace(0, 1, 200)
a1.axhline(0, color="#777777", lw=0.6)
for p0, a, b, col, lab in sc:
    a1.plot(p, a * (1 - p) - b * p, color=col, lw=1.7)
    ps = a / (a + b)
    if ps < 1:
        a1.plot(ps, 0, "o", ms=5, color=col, mec="white", mew=0.7, zorder=4)
    a1.plot(p0, a * (1 - p0) - b * p0, "s", ms=4, color=col, mec="white", mew=0.6, zorder=4)
a1.annotate("", xy=(0.685, 0.016), xytext=(0.745, 0.016),
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.9))
a1.text(0.6, -0.052, "$p^*=\\frac{2}{3}$", color=lm.CORAL, fontsize=7.5, ha="center")
a1.text(0.02, 0.105, "fix 0.10, break 0.05", color=lm.CORAL, fontsize=7.2)
a1.text(0.3, 0.215, "fix 0.30, break 0.05", color=lm.ACCENT, fontsize=7.2)
a1.text(0.63, 0.15, "fix 0.30, break 0", color=lm.GREEN, fontsize=7.2)
a1.text(0.98, 0.25, "squares: first drafts", fontsize=7, ha="right", color="#555555")
a1.set_xlim(0, 1); a1.set_ylim(-0.07, 0.32)
a1.set_xlabel("current accuracy $p$")
a1.set_ylabel("change in accuracy per round")
a1.set_title("(a) which way accuracy flows", loc="left", fontsize=8.5)

rng = np.random.default_rng(8)
T = 10
for p0, a, b, col, lab in sc:
    traj = [p0]
    for _ in range(T):
        traj.append(a + (1 - a - b) * traj[-1])
    a2.plot(range(T + 1), traj, color=col, lw=1.8)
    right = rng.random(2000) < p0
    sim = [right.mean()]
    for _ in range(T):
        u = rng.random(2000)
        right = np.where(right, u >= b, u < a)
        sim.append(right.mean())
    a2.plot(range(T + 1), sim, "o", ms=3.2, color=col, mec="white", mew=0.5, zorder=4)
    a2.text(T + 0.3, traj[-1], lab, color=col, fontsize=7.5, va="center")
    if a / (a + b) < 1:
        a2.axhline(a / (a + b), color=col, lw=0.6, ls=(0, (3, 2)))
a2.set_xlim(0, T); a2.set_ylim(0.35, 1.02)
a2.spines["bottom"].set_bounds(0, T)
a2.set_xticks(range(0, T + 1, 2))
a2.set_xlabel("rounds of critique and revision, $t$")
a2.set_ylabel("accuracy $p_t$")
a2.set_title("(b) accuracy over rounds", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch06_selfcorrect")
