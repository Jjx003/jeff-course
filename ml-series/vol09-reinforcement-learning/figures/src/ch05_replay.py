"""Ch05: why replay. Consecutive experience is highly correlated.

Mountain Car (Moore 1990; dynamics as in Sutton & Barto, Sec. 10.1). A
car in a valley pushes left/right/not at all; position x in [-1.2, 0.5],
velocity v in [-0.07, 0.07]. Behaviour: push in the direction of motion,
with a random action 20% of the time (seeded).
(a) phase-plane: every state visited in 6 episodes (grey), the 32 most recent
    transitions (a 'consecutive' minibatch) and 32 drawn uniformly from all
    of them (a 'replay' minibatch).
(b) autocorrelation of the position along the stream of experience.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

rng = np.random.default_rng(7)
def episode():
    x, v = rng.uniform(-0.6, -0.4), 0.0
    xs = []
    for t in range(1000):
        xs.append((x, v))
        a = (1 if v >= 0 else -1) if rng.random() > 0.2 else int(rng.integers(-1, 2))
        v = np.clip(v + 0.001 * a - 0.0025 * np.cos(3 * x), -0.07, 0.07)
        x = x + v
        if x < -1.2:
            x, v = -1.2, 0.0
        if x >= 0.5:
            break
    return np.array(xs)

eps = [episode() for _ in range(6)]
allp = np.concatenate(eps)
print("episode lengths:", [len(e) for e in eps], "total", len(allp))
recent = allp[-32:]
rand = allp[rng.choice(len(allp), 32, replace=False)]

# long stream for the autocorrelation
stream = np.concatenate([episode() for _ in range(60)])[:, 0]
z = stream - stream.mean()
lags = np.arange(0, 121)
ac = np.array([np.dot(z[:len(z) - L], z[L:]) / np.dot(z, z) for L in lags])
print("autocorr at lag 1, 8, 31:", ac[1].round(3), ac[8].round(3), ac[31].round(3))
print("spread (std of x) in recent batch %.3f, replay batch %.3f, all %.3f"
      % (recent[:, 0].std(), rand[:, 0].std(), allp[:, 0].std()))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
fig.subplots_adjust(wspace=0.32)
for e in eps:
    a1.plot(e[:, 0], e[:, 1] * 100, color=lm.GRAY, lw=0.5, alpha=0.45)
a1.plot(recent[:, 0], recent[:, 1] * 100, "o", color=lm.CORAL, ms=3.2, mec="white", mew=0.3,
        zorder=4)
a1.plot(rand[:, 0], rand[:, 1] * 100, "D", color=lm.ACCENT, ms=3.0, mec="white", mew=0.3,
        zorder=4)
a1.axvline(0.5, color=lm.GREEN, lw=1.0)
a1.text(0.47, 7.4, "goal", color=lm.GREEN, fontsize=7.5, ha="right")
lm.annotate(a1, "32 most recent\ntransitions", xy=(recent[20, 0], recent[20, 1] * 100),
            xytext=(-0.42, 1.6), color=lm.CORAL, ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
j = int(np.argmax(rand[:, 0] - 10 * (rand[:, 1] > 0)))
lm.annotate(a1, "32 drawn from\nthe replay memory", xy=(rand[j, 0], rand[j, 1] * 100),
            xytext=(-0.05, -7.0), color=lm.ACCENT, ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
a1.set_xlim(-1.25, 0.55)
a1.set_ylim(-8.5, 8.2)
a1.set_xlabel("position $x$")
a1.set_ylabel("velocity $v$ ($\\times 10^{-2}$)")
a1.set_title("(a) two minibatches from the same experience", fontsize=8.5)

a2.axvspan(0, 31, color=lm.CORAL, alpha=0.1, lw=0)
lm.annotate(a2, "lags found inside\none consecutive\nminibatch", xy=(22, 0.55),
            xytext=(78, 0.62), color=lm.CORAL, ha="center", va="center")
a2.axhline(0, color="#999999", lw=0.6)
a2.plot(lags, ac, color=lm.INK, lw=1.4)
a2.set_xlim(0, 120)
a2.set_ylim(-1.0, 1.05)
a2.set_xlabel("lag (steps apart)")
a2.set_ylabel("correlation of positions")
a2.set_title("(b) neighbours in time are alike", fontsize=8.5)
lm.save(fig, __file__, "ch05_replay")
