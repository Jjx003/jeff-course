"""Ch03: value iteration in the bridge gridworld (gamma = 1) from v_0 = 0.
Each panel: v_k (shading) and the policy that is greedy with respect to it
(arrows). Also prints the convergence numbers quoted in the text."""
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
hist = M.value_iteration(P, R, 1.0, sweeps=3000)
vstar = hist[-1]
pistar = M.greedy(M.q_from_v(P, R, vstar, 1.0))
nonterm = ~M.TERM
ks = [1, 2, 3, 4, 6, 9, 14, None]
norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()
fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 2.75))
fig.subplots_adjust(wspace=0.06, hspace=0.32, left=0, right=1, top=0.93, bottom=0.0)
for ax, k in zip(axes.flat, ks):
    v = vstar if k is None else hist[k]
    pi = M.greedy(M.q_from_v(P, R, v, 1.0))
    M.draw_grid(ax, v, norm, cm, term_labels=False, text=False, show_start=False)
    M.draw_policy(ax, M.greedy_ties(M.q_from_v(P, R, v, 1.0)), lm.INK, lw=0.7, scale=0.85,
                  values=v, norm=norm)
    vpi = M.evaluate_exact(P, R, pi, 1.0, M.TERM) if k is not None else vstar
    same = int(((pi.argmax(1) == pistar.argmax(1)) | M.TERM).sum() - M.TERM.sum())
    lab = r"$\mathbf{v}_*$ and $\pi_*$" if k is None else f"$k = {k}$"
    ax.set_title(lab + r":  $v(\mathrm{S}) = %.2f$" % v[M.IDX[M.START]], fontsize=7.8, pad=2.5,
                 color=lm.ACCENT if k is None else lm.INK)
    err = np.abs(v - vstar).max()
    print(k, "v(S)=%.3f err=%.3f  greedy agrees with pi* in %d/28 cells, greedy v(S)=%.3f"
          % (v[M.IDX[M.START]], err, same, vpi[M.IDX[M.START]]))
lm.save(fig, __file__, "ch03_vistrip")
for k in range(0, 45):
    err = np.abs(hist[k] - vstar).max()
    pi = M.greedy(M.q_from_v(P, R, hist[k], 1.0))
    ok = np.all((pi.argmax(1) == pistar.argmax(1)) | M.TERM)
    if k % 3 == 0 or ok:
        print("sweep", k, "err %.2e" % err, "greedy optimal everywhere:", ok)
    if ok:
        break
