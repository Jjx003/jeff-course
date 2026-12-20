"""Ch03: the Bellman update is a contraction.
(a) A two-state policy-evaluation example (P_pi, r_pi, gamma = 0.75 below; a toy
    MDP made up for the picture): iterates from five starts, and the max-norm
    'squares' of half-width gamma^k * d0 that trap them.
(b) Thermostat (gamma = 0.9): max-norm error of iterative policy evaluation
    (heat-only-when-cold rule) and of value iteration, against gamma^k bounds."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

Pp = np.array([[0.6, 0.4], [0.3, 0.7]])
rp = np.array([2.0, -1.0])
g = 0.75
vstar = np.linalg.solve(np.eye(2) - g * Pp, rp)
print("toy v_pi =", vstar)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                             gridspec_kw=dict(width_ratios=[1, 1.15]))
fig.subplots_adjust(wspace=0.32)
d0 = 6.0
starts = [vstar + d0 * np.array(u) for u in
          [(1, 1), (-1, 0.55), (0.3, -1), (-0.75, -1), (1, -0.35)]]
cols = [lm.BLUE, lm.CORAL, lm.GOLD, lm.PURPLE, lm.GREEN]
for k in range(6):
    h = d0 * g ** k
    a1.add_patch(Rectangle(vstar - h, 2 * h, 2 * h, fill=False,
                           ec=lm.ACCENT, lw=0.8, alpha=1 - 0.13 * k,
                           ls=(0, (3, 2)) if k else "-"))
    if k < 4:
        a1.text(vstar[0] + h - 0.1, vstar[1] - h + 0.1, f"$k={k}$", fontsize=7,
                color=lm.ACCENT, ha="right", va="bottom")
for s, c in zip(starts, cols):
    v = s.copy(); pts = [v.copy()]
    for _ in range(12):
        v = rp + g * Pp @ v; pts.append(v.copy())
    pts = np.array(pts)
    a1.plot(pts[:, 0], pts[:, 1], "-", color=c, lw=0.8, alpha=0.7)
    a1.plot(pts[:7, 0], pts[:7, 1], "o", color=c, ms=2.8, mec="white", mew=0.4)
a1.plot(*vstar, "*", color=lm.INK, ms=8, zorder=5)
lm.annotate(a1, "$\\mathbf{v}_\\pi$, the\nfixed point", xy=vstar + [-0.2, 0.2],
            xytext=(-2.75, 4.1), zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92))
a1.set_xlim(vstar[0] - d0 - 0.5, vstar[0] + d0 + 0.5)
a1.set_ylim(vstar[1] - d0 - 0.5, vstar[1] + d0 + 0.5)
a1.set_aspect("equal")
a1.set_xlabel("value of state 1, $v(1)$")
a1.set_ylabel("value of state 2, $v(2)$")
a1.set_title("(a) five starts, one destination", fontsize=8.5)

# (b) thermostat errors
rule = np.array([[1, 0], [0, 1], [0, 1.0]])
vr = M.evaluate_exact(M.T_P, M.T_R, rule, 0.9)
he = M.evaluate_iter(M.T_P, M.T_R, rule, 0.9, sweeps=60)
hv = M.value_iteration(M.T_P, M.T_R, 0.9, sweeps=400)
vs = hv[-1]
ks = np.arange(61)
ee = np.array([np.abs(x - vr).max() for x in he])
ev = np.array([np.abs(hv[k] - vs).max() for k in ks])
a2.semilogy(ks, ee[0] * 0.9 ** ks, color=lm.GRAY, lw=1.0, ls=(0, (3, 2)))
a2.semilogy(ks, ee, color=lm.ACCENT, lw=1.6)
a2.semilogy(ks, ev, color=lm.CORAL, lw=1.6)
a2.set_xlim(0, 60)
a2.set_ylim(1e-3, 3)
fig.canvas.draw()
def ang(x0, y0, x1, y1):
    p0 = a2.transData.transform((x0, y0)); p1 = a2.transData.transform((x1, y1))
    return np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
th = ang(30, 0.9 ** 30, 40, 0.9 ** 40)
a2.text(42, ee[0] * 0.9 ** 42 * 1.45, r"bound $\gamma^k\,\|\mathbf{v}_0-\mathbf{v}\|_\infty$",
        color=lm.GRAY, fontsize=7.5, rotation=th, ha="center", va="bottom", rotation_mode="anchor")
a2.text(30, ee[30] * 1.35, "policy evaluation", color=lm.ACCENT, fontsize=7.5,
        rotation=th, ha="center", va="bottom", rotation_mode="anchor")
a2.text(22, ev[22] * 0.72, "value iteration", color=lm.CORAL, fontsize=7.5,
        rotation=th, ha="center", va="top", rotation_mode="anchor")
a2.set_xlabel("sweep $k$")
a2.set_ylabel("max error $\\|\\mathbf{v}_k-\\mathbf{v}\\|_\\infty$")
a2.set_title("(b) the thermostat, $\\gamma = 0.9$", fontsize=8.5)
lm.save(fig, __file__, "ch03_contraction")
print("eval err k=10,20,50:", ee[[10, 20, 50]], "VI err", ev[[10, 20, 50]])
print("ratio tail eval", ee[50] / ee[49], "VI", ev[50] / ev[49])
