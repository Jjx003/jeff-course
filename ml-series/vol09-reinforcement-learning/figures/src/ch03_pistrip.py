"""Ch03: policy iteration in the bridge gridworld (gamma = 1), starting from
the uniformly random policy. Each panel: a policy (arrows) over its own exact
values v_pi (shading). Evaluation is exact (linear solve)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

P, R = M.grid_mdp()
rand = np.full((len(M.CELLS), 4), 0.25)
hist = M.policy_iteration(P, R, 1.0, rand, M.TERM)
vstar = M.value_iteration(P, R, 1.0, sweeps=3000)[-1]
norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()
n = len(hist)
fig, axs = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.25))
fig.subplots_adjust(wspace=0.07, hspace=0.3, left=0, right=0.99, top=0.91, bottom=0.03)
axes = axs.flat
for k, (ax, (pi, v)) in enumerate(zip(axes, hist)):
    M.draw_grid(ax, v, norm, cm, term_labels=False, text=False)
    M.draw_policy(ax, pi, lm.INK, lw=0.7, scale=0.85, values=v, norm=norm)
    ax.text(M.START[0] + 0.5, M.START[1] + 0.5, "", fontsize=5)
    name = r"$\pi_0$ (random)" if k == 0 else rf"$\pi_{k}$"
    ax.set_title(name + r":$\;\;v_{\pi_{%d}}(\mathrm{S}) = %.2f$" % (k, v[M.IDX[M.START]]),
                 fontsize=8.2, pad=2.5,
                 color=lm.ACCENT if k == n - 1 else lm.INK)
    print(k, "v(S) %.3f" % v[M.IDX[M.START]], "max gap to v* %.3f" % np.abs(v - vstar).max(),
          "min v %.1f" % v.min())
ax = axs.flat[5]
ax.set_axis_off()
ax = fig.add_axes([0.745, 0.11, 0.235, 0.22])
vs = [v[M.IDX[M.START]] for _, v in hist]
ax.plot(range(n), vs, "-o", color=lm.ACCENT, ms=3.5, lw=1.3)
ax.axhline(vstar[M.IDX[M.START]], color=lm.GRAY, lw=0.8, ls=":")
offs = {0: (0.18, 0, "left", "center"), 1: (0.15, -2.5, "left", "top"),
        2: (0.1, -2.5, "left", "top"), n - 1: (0, -3, "center", "top")}
for k, y in enumerate(vs):
    if k in offs:
        dx, dy, ha, va = offs[k]
        lab = f"{y:.2f}" if k == n - 1 else f"{y:.1f}"
        ax.text(k + dx, y + dy, lab.replace("-", "\u2212"), fontsize=7,
                color=lm.INK, va=va, ha=ha)
ax.set_xticks(range(n))
ax.set_xlabel("iteration $k$", fontsize=8, labelpad=1)
ax.set_ylabel(r"$v_{\pi_k}(\mathrm{S})$", fontsize=8, labelpad=1)
ax.set_ylim(-45, 6)
ax.set_xlim(-0.3, n - 0.4)

cax = fig.add_axes([0.765, 0.405, 0.195, 0.02])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal",
                  ticks=[-10, -5, 0, 5, 10])
cb.ax.tick_params(labelsize=7, length=2)
cb.outline.set_linewidth(0.4)
cax.set_title("shading: $v_\\pi(s)$", fontsize=7.6, pad=3)
lm.save(fig, __file__, "ch03_pistrip")
