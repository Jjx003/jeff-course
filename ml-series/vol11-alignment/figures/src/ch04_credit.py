"""Ch 4: credit assignment over tokens with a critic and GAE (Example 4.x).

Prompt: "What is the capital of Australia?"  Response (5 tokens):
"The | capital | is | Sydney | ." -- wrong, so the reward model scores it -1.
Per-token log-ratios log(pi/pi_ref) = (0.10, 0.02, 0.01, 0.40, 0.05), beta = 0.1,
so the per-token rewards are -beta*logratio, plus -1 on the last token.
Critic values V(s_1..s_5) = (0.40, 0.42, 0.41, 0.41, -0.90), V(end) = 0.
gamma = 1. (a) values and rewards; (b) GAE advantages for four lambdas.
All numbers are illustrative (chosen for the example), not from a real model.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
toks = ["The", "capital", "is", "Sydney", "."]
lr = np.array([0.10, 0.02, 0.01, 0.40, 0.05]); beta = 0.1
r = -beta * lr; r[-1] += -1.0
Vs = np.array([0.40, 0.42, 0.41, 0.41, -0.90, 0.0])
d = r + Vs[1:] - Vs[:-1]
lams = [0.0, 0.5, 0.95, 1.0]
A = {}
for lam in lams:
    a = np.zeros(5); g = 0.0
    for t in reversed(range(5)):
        g = d[t] + lam * g; a[t] = g
    A[lam] = a
print("rewards", r.round(3)); print("deltas", d.round(3))
for lam in lams:
    print(lam, A[lam].round(3))

fig, (a1, a2) = lm.figure("text", aspect=0.78, nrows=2,
                          gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.55))
x = np.arange(5)
# (a) value before each token, as a step path through the response
xv = np.arange(6) - 0.5
a1.plot(xv, Vs, "-o", color=lm.ACCENT, ms=4, lw=1.6, zorder=3)
for i, v in enumerate(Vs):
    off = 0.16 if i != 4 else -0.28
    a1.text(xv[i], v + off, f"{v:+.2f}", fontsize=7, color=lm.ACCENT, ha="center")
a1.bar(x, r, width=0.45, color=[lm.GRAY] * 4 + [lm.CORAL], alpha=0.75, zorder=2)
a1.text(4.5, -0.62, "reward on\nlast token:\n" + r"$-1.005$", fontsize=7,
        color=lm.CORAL, va="center", ha="left")
a1.text(1.0, -0.28, "per-token KL rewards: tiny", fontsize=7,
        color="#666666", ha="center")
a1.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
a1.text(-0.5, 0.75, r"critic $V(s_t)$", color=lm.ACCENT, fontsize=7.5, ha="left")
a1.set_xticks(x); a1.set_xticklabels(toks); a1.tick_params(axis="x", length=0)
a1.set_xlim(-0.8, 5.6); a1.set_ylim(-1.25, 0.95)
a1.set_yticks([-1, 0, 0.5])
a1.spines["bottom"].set_visible(False)
a1.set_title("(a) the critic's verdict drops at the culprit token", loc="left", fontsize=8.5)
# (b) advantages
cols = {0.0: lm.ACCENT, 0.5: lm.GREEN, 0.95: lm.GOLD, 1.0: lm.CORAL}
w = 0.19
for k, lam in enumerate(lams):
    a2.bar(x + (k - 1.5) * w, A[lam], width=w * 0.92, color=cols[lam], zorder=2,
           label=rf"$\lambda={lam:g}$")
a2.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
a2.set_xticks(x); a2.set_xticklabels(toks); a2.tick_params(axis="x", length=0)
a2.spines["bottom"].set_visible(False)
a2.set_xlim(-0.8, 5.6); a2.set_ylim(-1.6, 0.25)
a2.set_ylabel(r"advantage $\hat A_t$")
a2.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=7.3, handlelength=1.0)
a2.set_title(r"(b) how far back GAE spreads the blame", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_credit")
