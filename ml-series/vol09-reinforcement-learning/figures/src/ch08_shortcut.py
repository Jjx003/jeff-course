"""Ch08: when the world changes. Sutton & Barto's shortcut maze: a wall
along row 3 with a gap at the left end; after 3000 steps a second gap opens
at the right end, making a shorter route. Dyna-Q vs Dyna-Q+ (kappa = 1e-3),
n = 50 planning updates per step, alpha = 0.1, eps = 0.1, gamma = 0.95,
16 runs. Also prints what happens when kappa is too large.

ch08_shortcut : cumulative reward against time steps, with the two mazes
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import FancyBboxPatch
import lmstyle as lm
import ch08_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
T, CHANGE, RUNS, N = 8000, 3000, 16, 50
START, GOAL = (5, 3), (0, 8)


def run(kappa, rng):
    mz = C.Maze(6, 9, C.shortcut_walls(False), START, GOAL)
    ag = C.DynaAgent(mz, N, rng, kappa=kappa)
    cum = np.zeros(T)
    tot, s = 0.0, mz.start
    for t in range(T):
        if t == CHANGE:
            mz.walls = set(C.shortcut_walls(True))
        a = ag.act(s)
        s2, r, d = mz.step(s, a)
        ag.observe(s, a, r, s2, d)
        tot += r
        cum[t] = tot
        s = mz.start if d else s2
    return cum


res = {}
for kappa in (0.0, 1e-3):
    cs = np.array([run(kappa, np.random.default_rng(i)) for i in range(RUNS)])
    res[kappa] = cs.mean(0)
    late = (cs[:, -1] - cs[:, -2001]) / 2000
    print(f"kappa={kappa}: reward by step 3000 {res[kappa][CHANGE-1]:.0f}, by end {res[kappa][-1]:.0f}; "
          f"steps per goal over last 2000 steps {1/late.mean():.1f}; runs using shortcut "
          f"{np.sum(1/late < 14)}/{RUNS}")
cs = np.array([run(3e-3, np.random.default_rng(i)) for i in range(4)])
print(f"kappa=3e-3: reward by end {cs[:, -1].mean():.0f}")
print("shortest routes: before", C.Maze(6, 9, C.shortcut_walls(False), START, GOAL).shortest(),
      "after", C.Maze(6, 9, C.shortcut_walls(True), START, GOAL).shortest())

fig, ax = lm.figure("text", aspect=0.6)
t = np.arange(1, T + 1)
ax.plot(t, res[0.0], color=lm.GRAY, lw=1.7)
ax.plot(t, res[1e-3], color=ACC, lw=1.7)
ax.axvline(CHANGE, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
ax.text(CHANGE + 80, 5, "shortcut\nopens", color=lm.CORAL, fontsize=7.6, va="bottom")
ax.text(7450, res[1e-3][7449] + 28, "Dyna-Q+", color=ACC, fontsize=8.5, ha="right", va="bottom")
ax.text(7000, res[0.0][6999] - 30, "Dyna-Q", color="#6B7078", fontsize=8.5, ha="left", va="top")
ax.set_xlim(0, T)
ax.set_ylim(0, res[1e-3][-1] * 1.12)
ax.set_xlabel("time steps")
ax.set_ylabel("cumulative reward\n(goals reached, average of %d runs)" % RUNS)


def mini(rect, walls, title):
    ia = ax.inset_axes(rect)
    for r in range(6):
        for c in range(9):
            x, y = c, 5 - r
            w = (r, c) in walls
            ia.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), 0.88, 0.88,
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        fc="#5D6D7E" if w else "#F4F6F8",
                                        ec="#5D6D7E" if w else "#C9CED4", lw=0.4))
    for (r, c), tt, col in ((START, "S", lm.INK), (GOAL, "G", "#24713C")):
        ia.text(c + 0.5, 5.5 - r, tt, ha="center", va="center", fontsize=6.5,
                fontweight="bold", color=col)
    ia.set_xlim(0, 9); ia.set_ylim(0, 6); ia.set_aspect("equal"); ia.axis("off")
    ia.set_title(title, fontsize=7.4, pad=1.5, color=lm.INK)


mini([0.02, 0.56, 0.27, 0.36], set(C.shortcut_walls(False)), "steps 1–3000")
mini([0.405, 0.56, 0.27, 0.36], set(C.shortcut_walls(True)), "after step 3000")
lm.save(fig, __file__, "ch08_shortcut")
