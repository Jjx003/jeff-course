"""Ch03: iterative policy evaluation of the 'long way round' policy in the
bridge gridworld (gamma = 1), starting from v_0 = 0. Panel k shows v_k, which
equals the expected sum of the first k rewards."""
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
pi = M.policy_matrix(M.safe)
hist = M.evaluate_iter(P, R, pi, 1.0, sweeps=400)
vinf = M.evaluate_exact(P, R, pi, 1.0, M.TERM)
print("max diff after 400 sweeps", np.abs(hist[-1] - vinf).max())
ks = [0, 1, 2, 4, 8, 16, 32, None]
norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()
fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 2.75))
fig.subplots_adjust(wspace=0.06, hspace=0.32, left=0, right=1, top=0.93, bottom=0.0)
for ax, k in zip(axes.flat, ks):
    v = vinf if k is None else hist[k]
    M.draw_grid(ax, v, norm, cm, fmt="{:.0f}", fs=7, term_labels=False)
    err = np.abs(v - vinf).max()
    lab = r"$k\to\infty$: $v_\pi$" if k is None else f"$k = {k}$"
    extra = "" if k is None else r"   max error $%s$" % (f"{err:.1f}" if err >= 0.1 else f"{err:.3f}")
    ax.set_title(lab + extra, fontsize=7.8, pad=2.5,
                 color=lm.ACCENT if k is None else lm.INK)
    print(k, "v(S)=%.3f" % v[M.IDX[M.START]], "err %.3f" % err)
lm.save(fig, __file__, "ch03_evalstrip")
