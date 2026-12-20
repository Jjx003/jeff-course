"""Ch08: Dyna-Q on Sutton & Barto's 6 x 9 maze.

ch08_dyna_curves   : steps per episode for n = 0, 5, 50 planning updates per
                     real step (30 runs; alpha = 0.1, eps = 0.1, gamma = 0.95)
ch08_dyna_policies : greedy actions after episode 1 plus 20 steps of
                     episode 2, for n = 0 and n = 50 (same random seed)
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
mz = C.dyna_maze()
RUNS, EPI = 30, 50

# ------------------------------------------------------------------ curves
cols = {0: lm.GRAY, 5: lm.BLUE, 50: ACC}
res = {}
for n in (0, 5, 50):
    rng = np.random.default_rng(1)
    res[n] = np.mean([C.run_episodes(mz, n, EPI, rng)[0] for _ in range(RUNS)], 0)
    print(f"n={n}: ep1 {res[n][0]:.0f} ep2 {res[n][1]:.0f} ep3 {res[n][2]:.0f} "
          f"ep5 {res[n][4]:.0f} ep10 {res[n][9]:.0f} ep20 {res[n][19]:.0f} last10 {res[n][-10:].mean():.1f}")
    # first episode within 2 steps of the final level
    lvl = res[n][-10:].mean()
    print("   reaches <= 1.25*final at episode", int(np.argmax(res[n] <= 1.25 * lvl)) + 1)

fig, ax = lm.figure("text", aspect=0.55)
ep = np.arange(1, EPI + 1)
for n in (0, 5, 50):
    ax.plot(ep, res[n], color=cols[n], lw=1.7)
ax.set_yscale("log")
ax.axhline(14, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(50, 12.2, "shortest path: 14 steps", color=lm.GRAY, fontsize=7.4, ha="right", va="top")
lm.annotate(ax, "$n=0$ (plain Q-learning)", xy=(12, res[0][11]), xytext=(15, 260), color="#6B7078")
lm.annotate(ax, "$n=5$", xy=(3.3, res[5][2]*0.85), xytext=(7, 62), color=lm.BLUE)
lm.annotate(ax, "$n=50$", xy=(2.1, res[50][1]*0.8), xytext=(5.5, 11.6), color=ACC)
lm.annotate(ax, "episode 1: all three wander\nfor roughly 800–900 steps", xy=(1.15, 870), xytext=(4, 700), color=lm.INK)
ax.set_xlim(1, 50)
ax.set_ylim(10, 1300)
ax.set_yticks([10, 20, 50, 100, 200, 500, 1000])
ax.set_yticklabels(["10", "20", "50", "100", "200", "500", "1000"])
ax.minorticks_off()
ax.set_xticks([1, 10, 20, 30, 40, 50])
ax.set_xlabel("episode")
ax.set_ylabel("steps per episode\n(average of %d runs, log scale)" % RUNS)
lm.save(fig, __file__, "ch08_dyna_curves")


# ------------------------------------------------------------------ policies
def snapshot(n, seed=3, extra=20):
    rng = np.random.default_rng(seed)
    ag = C.DynaAgent(mz, n, rng)
    for e in range(2):
        s, k = mz.start, 0
        while True:
            if e == 1 and k == extra:
                return ag, s
            a = ag.act(s)
            s2, r, done = mz.step(s, a)
            ag.observe(s, a, r, s2, done)
            k += 1
            s = s2
            if done:
                break
    return ag, s


fig, axes = lm.figure("text", aspect=0.36, ncols=2)
for ax, n, lab in zip(axes, (0, 50), ("(a) without planning ($n=0$)", "(b) with planning ($n=50$)")):
    ag, pos = snapshot(n)
    arrows = C.greedy_arrows(ag.Q, mz)
    print(f"n={n}: cells with a preference: {sum(v is not None for v in arrows.values())}"
          f" of {len(arrows)}")
    for r in range(mz.rows):
        for c in range(mz.cols):
            x, y = c, mz.rows - 1 - r
            wall = (r, c) in mz.walls
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="#5D6D7E" if wall else "#F4F6F8",
                                        ec="#5D6D7E" if wall else "#C9CED4", lw=0.5))
            a = arrows.get((r, c))
            if a is not None:
                dx, dy = C.ARROW[a]
                ax.annotate("", xy=(x + 0.5 + 0.3 * dx, y + 0.5 + 0.3 * dy),
                            xytext=(x + 0.5 - 0.3 * dx, y + 0.5 - 0.3 * dy),
                            arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.3,
                                            mutation_scale=9))
    for (r, c), t, col in ((mz.start, "S", lm.INK), (mz.goal, "G", "#24713C")):
        x, y = c, mz.rows - 1 - r
        ax.text(x + 0.5, y + 0.5, t, ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=col, zorder=5,
                bbox=dict(boxstyle="circle,pad=0.18", fc="white",
                          ec=col if t == "G" else lm.INK, lw=0.7))
    x, y = pos[1], mz.rows - 1 - pos[0]
    ax.add_patch(FancyBboxPatch((x + 0.12, y + 0.12), 0.76, 0.76,
                                boxstyle="round,pad=0,rounding_size=0.1",
                                fc="none", ec=lm.CORAL, lw=1.3, zorder=6))
    ax.set_xlim(0, mz.cols)
    ax.set_ylim(0, mz.rows)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(lab, fontsize=8.5, pad=3)
lm.save(fig, __file__, "ch08_dyna_policies")
