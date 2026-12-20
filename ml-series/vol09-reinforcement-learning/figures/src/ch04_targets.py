"""Ch04: the two targets for V(S) in the bridge gridworld.

ch04_targets : (a) histogram of Monte Carlo returns G from S under the
               optimal policy of Chapter 3; (b) the distribution of the TD
               target R + v(S') from S (computed exactly; v = v_pi).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch04_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT

vstar, qstar = C.grid_value_iteration()
pi = qstar.argmax(1)
v = C.grid_eval(pi)
s0 = C.IDX[C.START]
print("v_pi(S) = %.4f  (v*(S) = %.4f)" % (v[s0], vstar[s0]))

# (a) Monte Carlo returns
rng = np.random.default_rng(4)
env = C.Grid(rng)
G = []
for _ in range(20000):
    s, g = s0, 0.0
    while True:
        s, r, done = env.step(s, pi[s])
        g += r
        if done:
            break
    G.append(g)
G = np.array(G)
print("MC: mean %.3f  sd %.3f  var %.2f  min %d max %d  frac pit %.3f" %
      (G.mean(), G.std(), G.var(), G.min(), G.max(), np.mean(G <= -10)))

# (b) TD target distribution, exact
P, R = C.grid_mdp()
outs = {}
for s2 in np.flatnonzero(P[s0, pi[s0]]):
    rr = C.grid_reward(C.CELLS[s2])
    tgt = rr + (0.0 if C.TERM[s2] else v[s2])
    outs[s2] = (P[s0, pi[s0], s2], tgt)
probs = np.array([p for p, _ in outs.values()])
tg = np.array([t for _, t in outs.values()])
mean = probs @ tg
var = probs @ (tg - mean) ** 2
print("TD target outcomes:", {C.CELLS[k]: (round(p, 2), round(t, 3)) for k, (p, t) in outs.items()})
print("TD: mean %.3f var %.3f sd %.3f" % (mean, var, np.sqrt(var)))

fig, axes = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.2), sharex=True)
fig.subplots_adjust(hspace=0.55)
ax = axes[0]
bins = np.arange(G.min() - 0.5, G.max() + 1.5, 1.0)
h, e = np.histogram(G, bins=bins)
ctr = 0.5 * (e[1:] + e[:-1])
pos = ctr > -10.5
ax.bar(ctr[pos], h[pos] / len(G), width=0.85, color=lm.CORAL, alpha=0.85, lw=0)
ax.bar(ctr[~pos], h[~pos] / len(G), width=0.85, color=lm.CORAL, alpha=0.45, lw=0)
ax.axvline(G.mean(), color=lm.INK, lw=1.0, ls=(0, (3, 2)))
ax.set_title("(a) Monte Carlo target: the whole return $G$ (20,000 episodes)",
             loc="left", fontsize=8, color=lm.CORAL, pad=6)
ax.set_ylabel("fraction")
lm.annotate(ax, "reached the goal", (-2.2, 0.13), (-9.5, 0.19), color=lm.INK)
lm.annotate(ax, "fell into a pit", (-14.0, 0.014), (-20.5, 0.09), color=lm.INK)
ax.text(G.mean() + 0.6, 0.27, "mean $%.2f$" % G.mean(), fontsize=7.3, color=lm.INK)
ax.text(-20.5, 0.23, "spread: sd $%.2f$" % G.std(), fontsize=7.2, color=lm.INK)
ax.set_ylim(0, 0.3)

ax = axes[1]
for (p, t) in outs.values():
    ax.vlines(t, 0, p, color=ACC, lw=2.2)
    ax.plot(t, p, "o", color=ACC, ms=4)
ax.axvline(mean, color=lm.INK, lw=1.0, ls=(0, (3, 2)))
ax.set_title("(b) TD target: one reward plus the value of where you land",
             loc="left", fontsize=8, color=ACC, pad=6)
ax.set_ylabel("probability")
ax.set_ylim(0, 1.0)
ax.set_xlabel("target value for $V(\\mathrm{S})$")
big = max(outs.values())
small = sorted(pt for pt in outs.values() if pt is not big)
ax.text(big[1] + 0.5, big[0] - 0.02, "moved up as intended\n(prob. 0.8)",
        fontsize=7.2, color=ACC, va="top")
ax.text(small[0][1] - 0.5, 0.2, "slipped sideways\n(prob. 0.1 each)",
        fontsize=7.2, color=ACC, ha="right", va="center")
ax.text(-20.5, 0.62, "spread: sd $%.2f$\n(vs. $%.2f$ in (a))" % (np.sqrt(var), G.std()),
        fontsize=7.2, color=lm.INK, va="center")
ax.set_xlim(G.min() - 1, G.max() + 1.5)
lm.save(fig, __file__, "ch04_targets")
