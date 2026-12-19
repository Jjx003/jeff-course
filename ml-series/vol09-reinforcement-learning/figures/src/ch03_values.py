"""Ch03: state values of the two Chapter-1 gridworld policies (gamma = 1),
computed exactly by solving the Bellman expectation equations."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

P, R = M.grid_mdp()
pols = [("bridge", M.bridge, lm.ACCENT, "(a) take the bridge"),
        ("safe", M.safe, lm.PURPLE, "(b) the long way round")]
vals = {n: M.evaluate_exact(P, R, M.policy_matrix(f), 1.0, M.TERM) for n, f, _, _ in pols}
for n in vals:
    print(n, "v(S) = %.3f" % vals[n][M.IDX[M.START]], "min %.2f" % vals[n].min())

norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.95))
fig.subplots_adjust(wspace=0.05, left=0, right=1, top=0.88, bottom=0.0)
for ax, (n, f, col, lab) in zip(axes, pols):
    M.draw_grid(ax, vals[n], norm, cm, fmt="{:.1f}", fs=7, ty=0.66)
    M.draw_policy(ax, M.policy_matrix(f), col, lw=0.8, scale=0.8, cy=0.3,
                  values=vals[n], norm=norm)
    ax.set_title(lab + r"$\;\;v_\pi(\mathrm{S}) = %.2f$" % vals[n][M.IDX[M.START]],
                 fontsize=8.3, color=col, pad=3)
lm.save(fig, __file__, "ch03_values")
