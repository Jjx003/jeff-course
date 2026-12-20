"""Ch03: one step of policy improvement in the bridge gridworld (gamma = 1).
(a) q_pi(s, a) of the bridge policy, one triangle per action (pointing the way
    the action pushes), with the policy's own arrows; gold outlines mark cells
    where another action has a higher q.
(b) the greedy policy pi' and its exact values v_pi'."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon, FancyBboxPatch
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

P, R = M.grid_mdp()
pi = M.policy_matrix(M.bridge)
v = M.evaluate_exact(P, R, pi, 1.0, M.TERM)
q = M.q_from_v(P, R, v, 1.0)
h = M.policy_iteration(P, R, 1.0, pi, M.TERM)
pi1, v1 = h[1]
changed = [c for c in M.CELLS if not M.terminal(c)
           and pi[M.IDX[c]].argmax() != pi1[M.IDX[c]].argmax()]
print("changed:", changed)
norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95))
fig.subplots_adjust(wspace=0.05, left=0, right=1, top=0.88, bottom=0.0)
M.draw_grid(a1, None, term_labels=True, fs=7)
TRI = {"U": [(0, 0), (-1, 1), (1, 1)], "D": [(0, 0), (-1, -1), (1, -1)],
       "L": [(0, 0), (-1, -1), (-1, 1)], "R": [(0, 0), (1, -1), (1, 1)]}
for c in M.CELLS:
    if M.terminal(c):
        continue
    i = M.IDX[c]
    cx, cy = c[0] + 0.5, c[1] + 0.5
    for j, a in enumerate(M.G_ACTIONS):
        pts = [(cx + 0.43 * u, cy + 0.43 * w) for u, w in TRI[a]]
        a1.add_patch(Polygon(pts, closed=True, fc=cm(norm(q[i, j])), ec="white", lw=0.5))
M.draw_policy(a1, pi, lm.INK, lw=0.8, scale=0.6, offset=0.0, halo=True)
for ax in (a1, a2):
    for c in changed:
        ax.add_patch(FancyBboxPatch((c[0] + 0.03, c[1] + 0.03), 0.94, 0.94,
                                    boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="none", ec=lm.GOLD, lw=1.6, zorder=6))
a1.set_title(r"(a) $q_\pi(s,a)$ for the bridge policy", fontsize=8.3, pad=3)
M.draw_grid(a2, v1, norm, cm, fmt="{:.1f}", fs=7, ty=0.66)
M.draw_policy(a2, pi1, lm.ACCENT, lw=0.8, scale=0.8, cy=0.3, values=v1, norm=norm)
a2.set_title(r"(b) greedy $\pi'$:  $v_{\pi'}(\mathrm{S}) = %.2f$" % v1[M.IDX[M.START]],
             fontsize=8.3, color=lm.ACCENT, pad=3)
lm.save(fig, __file__, "ch03_qgreedy")
print("S:", q[M.IDX[M.START]].round(2))
