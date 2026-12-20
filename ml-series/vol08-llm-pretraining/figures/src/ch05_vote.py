"""Chapter 5: self-consistency (majority vote over sampled reasoning chains).
Each sampled chain ends in the correct answer with probability p, otherwise
in one of several wrong answers.  Majority vote over n samples, ties broken
uniformly at random.  Monte Carlo, 200,000 trials per point (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
rng = np.random.default_rng(11)
TR = 200000
cases = [
    ("60% right, errors scattered", [0.6] + [0.1] * 4, A),
    ("35% right, errors scattered", [0.35] + [0.05] * 13, lm.BLUE),
    ("30% right, one popular wrong answer (50%)", [0.3, 0.5] + [0.05] * 4, lm.CORAL),
]
ns = np.array([1, 2, 3, 4, 5, 7, 9, 11, 15, 20, 25, 30, 40])


def vote_acc(n, probs):
    cnt = rng.multinomial(n, probs, size=TR)
    mx = cnt.max(1)
    ties = (cnt == mx[:, None]).sum(1)
    return np.mean((cnt[:, 0] == mx) / ties)


fig, ax = lm.figure("text", aspect=0.55)
for lab, probs, col in cases:
    acc = np.array([vote_acc(n, probs) for n in ns])
    ax.plot(ns, acc, color=col, marker="o", ms=2.8)
    print(lab, np.round(acc, 3))
ax.text(40, 0.955, "60% right, errors scattered", color=A, fontsize=7.2, ha="right", va="top")
ax.text(40, 0.80, "35% right, errors scattered", color=lm.BLUE, fontsize=7.2, ha="right", va="top")
ax.text(40, 0.17, "30% right, but one wrong answer\ncomes up 50% of the time", color=lm.CORAL,
        fontsize=7.2, ha="right", va="bottom")
ax.set_xlim(0, 41); ax.set_ylim(0, 1.02)
ax.set_xlabel("sampled reasoning chains, $n$", labelpad=1)
ax.set_ylabel("accuracy of the majority answer", labelpad=2)
lm.save(fig, __file__, "ch05_vote")
