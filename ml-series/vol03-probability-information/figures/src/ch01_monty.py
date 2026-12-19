"""Chapter 1: Monty Hall by simulation.
Running fraction of wins for 'always stay' and 'always switch' over 3,000 simulated
games (seeded). The host knows where the car is, always opens a goat door you did
not pick (choosing at random when he has a choice), and always offers the switch."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="1E8449")

rng = np.random.default_rng(1990)
G = 3000
car = rng.integers(0, 3, G)
pick = rng.integers(0, 3, G)
opened = np.empty(G, int)
for g in range(G):
    choices = [d for d in range(3) if d != pick[g] and d != car[g]]
    opened[g] = rng.choice(choices)
switch_to = 3 - pick - opened            # the remaining closed door (doors 0+1+2 = 3)
win_stay = (pick == car)
win_switch = (switch_to == car)
assert np.all(win_stay ^ win_switch)     # exactly one of the two strategies wins each game
n = np.arange(1, G + 1)
rs, rw = np.cumsum(win_stay) / n, np.cumsum(win_switch) / n
for k in [10, 100, 1000, 3000]:
    print(f"after {k}: stay {rs[k-1]:.3f}, switch {rw[k-1]:.3f}")

fig, ax = lm.figure("text", aspect=0.5)
ax.axhline(2 / 3, color=lm.ACCENT, lw=0.6, ls=(0, (3, 2)))
ax.axhline(1 / 3, color=lm.CORAL, lw=0.6, ls=(0, (3, 2)))
ax.axhline(1 / 2, color=lm.GRAY, lw=0.5, ls=(0, (1, 2)))
ax.plot(n, rw, color=lm.ACCENT, lw=1.5)
ax.plot(n, rs, color=lm.CORAL, lw=1.5)
ax.set_xscale("log"); ax.set_xlim(1, G); ax.set_ylim(0, 1)
ax.set_xticks([1, 10, 100, 1000, 3000]); ax.set_xticklabels(["1", "10", "100", "1,000", "3,000"])
ax.minorticks_off()
ax.set_yticks([0, 1 / 3, 1 / 2, 2 / 3, 1]); ax.set_yticklabels(["0", "1/3", "1/2", "2/3", "1"])
ax.set_xlabel("number of games played (log scale)")
ax.set_ylabel("fraction of games won")
ax.text(2600, 2 / 3 + 0.05, f"always switch: {rw[-1]:.3f}", color=lm.ACCENT, ha="right", fontsize=8.5)
ax.text(2600, 1 / 3 - 0.05, f"always stay: {rs[-1]:.3f}", color=lm.CORAL, ha="right", va="top",
        fontsize=8.5)
ax.text(150, 0.515, "the tempting answer, 1/2", color=lm.GRAY, fontsize=7.5, va="bottom")
lm.save(fig, __file__, "ch01_monty")
