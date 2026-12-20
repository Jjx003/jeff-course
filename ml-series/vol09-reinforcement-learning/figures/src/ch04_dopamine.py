"""Ch04: the TD error in a simulated conditioning experiment.

A cue appears at step 5 of each trial and a reward of 1 arrives 10 steps
later. The state is "how many steps since the cue" (a tapped delay line);
before the cue the agent is in a waiting state whose value is held at 0,
because cues arrive at unpredictable times. TD(0), gamma = 1, alpha = 0.2.

ch04_dopamine : delta_t over a trial, at four moments of training
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
T, CUE, DELAY, ALPHA = 24, 5, 10, 0.2
REW = CUE + DELAY            # reward arrives on entering step REW


def trial(V, learn=True, reward=True):
    """Run one trial; return delta_t for t = 0..T-2 (transition t -> t+1)."""
    deltas = np.zeros(T - 1)
    for t in range(T - 1):
        # state index: -1 = waiting (value 0), k = k steps since cue
        k, k2 = t - CUE, t + 1 - CUE
        v = V[k] if 0 <= k < len(V) else 0.0
        v2 = V[k2] if 0 <= k2 < len(V) else 0.0
        r = 1.0 if (reward and t + 1 == REW) else 0.0
        d = r + v2 - v
        deltas[t] = d
        if learn and 0 <= k < len(V):
            V[k] += ALPHA * d
    return deltas


V = np.zeros(DELAY)          # values of the steps cue..reward-1
rows = []
for n in range(1, 501):
    d = trial(V)
    if n in (1, 15, 500):
        rows.append((n, d.copy()))
omit = trial(V.copy(), learn=False, reward=False)
print("trained V:", V.round(3))
for n, d in rows:
    print(n, d.round(2))
print("omitted:", omit.round(2))

labels = ["(a) trial 1: a surprise at the reward",
          "(b) trial 15: the error creeps back in time (note the zoomed scale)",
          "(c) trial 500: the cue is the surprise; the reward is expected",
          "(d) trained, but the reward is withheld: a dip"]
data = [d for _, d in rows] + [omit]
fig, axes = plt.subplots(4, 1, figsize=(lm.WIDTHS["text"], 3.1), sharex=True)
fig.subplots_adjust(hspace=0.7)
tt = np.arange(T - 1) + 1          # delta_t plotted at the time it is computed
for ax, d, lab in zip(axes, data, labels):
    cols = [ACC if x >= 0 else lm.CORAL for x in d]
    ax.bar(tt, d, width=0.62, color=cols, lw=0)
    ax.axhline(0, color="#9AA0A6", lw=0.6)
    ax.axvline(CUE, color=lm.GOLD, lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.axvline(REW, color=lm.GREEN, lw=0.9, ls=(0, (3, 2)), zorder=0)
    if "15" in lab:                 # small, spread-out errors: zoom in
        ax.set_ylim(-0.33, 0.33)
        ax.set_yticks([-0.3, 0, 0.3])
        ax.set_yticklabels(["\u22120.3", "0", "0.3"])
    else:
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([-1, 0, 1])
    ax.set_title(lab, loc="left", fontsize=7.8, pad=2)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
axes[3].text(REW + 0.6, -0.2, "the expected reward did not come", fontsize=7,
             color=lm.CORAL, va="top")
axes[3].set_xticks([CUE, REW])
axes[3].set_xticklabels(["cue\nappears", "reward\ntime"])
axes[3].get_xticklabels()[0].set_color("#9C7012")
axes[3].get_xticklabels()[1].set_color("#24713C")
fig.text(0.015, 0.5, "TD error $\\delta_t$", rotation=90, va="center", fontsize=9)
lm.save(fig, __file__, "ch04_dopamine")
