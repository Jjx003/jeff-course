"""Ch03: optimal policies of the bridge gridworld (gamma = 1) for three
different step rewards, found by value iteration. Gold outlines: the optimal
action deliberately walks into a wall or the edge (the 'crab walk'); coral
outlines (dark red): the optimal action deliberately heads into a pit."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

steps = [(-0.1, "(a) step reward $-0.1$"), (-1.0, "(b) step reward $-1$ (Chapter 1)"),
         (-5.0, "(c) step reward $-5$")]
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 1.72))
fig.subplots_adjust(wspace=0.06, left=0, right=1, top=0.86, bottom=0.0)
norm = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=10)
cm = M.value_cmap()
for ax, (st, lab) in zip(axes, steps):
    P, R = M.grid_mdp(step=st)
    v = M.value_iteration(P, R, 1.0, sweeps=4000)[-1]
    q = M.q_from_v(P, R, v, 1.0)
    pi = M.greedy_ties(q, tol=1e-7)
    M.draw_grid(ax, v, norm, cm, term_labels=False, text=False)
    M.draw_policy(ax, pi, lm.INK, lw=0.8, scale=0.9, values=v, norm=norm)
    bump, dive = [], []
    for c in M.CELLS:
        if M.terminal(c):
            continue
        a = M.G_ACTIONS[q[M.IDX[c]].argmax()]
        n = (c[0] + M.MOVES[a][0], c[1] + M.MOVES[a][1])
        if not (0 <= n[0] < M.W and 0 <= n[1] < M.H) or n in M.WALLS:
            bump.append(c)
        elif n in M.PITS:
            dive.append(c)
    for cells, col in [(bump, lm.GOLD), (dive, "#7A1F0B")]:
        for c in cells:
            ax.add_patch(FancyBboxPatch((c[0] + 0.03, c[1] + 0.03), 0.94, 0.94,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="none", ec=col, lw=1.5, zorder=6))
    ax.set_title(lab + r":  $v_*(\mathrm{S}) = %.2f$" % v[M.IDX[M.START]], fontsize=7.6, pad=3)
    print(st, "v*(S)=%.3f" % v[M.IDX[M.START]], "bump", bump, "dive", dive,
          "S action", M.G_ACTIONS[q[M.IDX[M.START]].argmax()], q[M.IDX[M.START]].round(3))
lm.save(fig, __file__, "ch03_optimal")
